import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';

import { executeProjectFileJourney, observeBrowserErrors } from './run-project-file-journey.mjs';

const createPreview = () => {
  const preview = new EventEmitter();

  preview.pid = 123;
  preview.stderr = new EventEmitter();

  return preview;
};

const createSuccessfulDependencies = (events, overrides = {}) => {
  const preview = createPreview();
  const dependencies = {
    createTempDirectory: () => {
      events.push('temp:create');
      return '/tmp/project-file-journey-test';
    },
    killPreview: (_pid, signal) => {
      events.push(`preview:${signal}`);
      queueMicrotask(() => preview.emit('exit', 0, signal));
    },
    launchBrowser: () => ({
      close: () => {
        events.push('browser:close');
      },
    }),
    now: () => performance.now(),
    removeTempDirectory: () => {
      events.push('temp:remove');
    },
    runRoundTrip: () => ({ projectId: 'imported-project' }),
    spawnPreview: () => preview,
    startBackend: () => ({
      close: () => {
        events.push('backend:close');
      },
    }),
    waitForPreview: () => undefined,
    ...overrides,
  };

  return { dependencies, preview };
};

test('the deadline starts before setup and disposes a backend that resolves after timeout', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const events = [];
  const starting = Promise.withResolvers();
  const backend = Promise.withResolvers();
  const { dependencies } = createSuccessfulDependencies(events, {
    startBackend: ({ signal }) => {
      starting.resolve(signal);
      return backend.promise;
    },
  });
  const journey = executeProjectFileJourney({ dependencies, timeoutMs: 1_000 });
  const signal = await starting.promise;
  t.mock.timers.tick(999);
  assert.equal(signal.aborted, false);
  t.mock.timers.tick(1);
  assert.equal(signal.aborted, true);

  backend.resolve({ close: () => events.push('backend:close') });
  await assert.rejects(journey, /exceeded its 1-second timeout/);
  assert.deepEqual(events, ['temp:create', 'backend:close', 'temp:remove']);
});

test('teardown attempts every owned resource and preserves the primary failure', async () => {
  const events = [];
  const { dependencies, preview } = createSuccessfulDependencies(events, {
    killPreview: (_pid, signal) => {
      events.push(`preview:${signal}`);

      if (signal === 'SIGKILL') {
        queueMicrotask(() => preview.emit('exit', 0, signal));
      }
    },
    launchBrowser: () => ({
      close: () => {
        events.push('browser:close');
        throw new Error('browser cleanup failed');
      },
    }),
    removeTempDirectory: () => {
      events.push('temp:remove');
    },
    runRoundTrip: ({ contexts }) => {
      contexts.add({
        close: async () => {
          await Promise.resolve();
          events.push('context:close');
          throw new Error('context cleanup failed');
        },
      });
      throw new Error('primary journey failure');
    },
    startBackend: () => ({
      close: () => {
        events.push('backend:close');
        throw new Error('backend cleanup failed');
      },
    }),
  });

  await assert.rejects(executeProjectFileJourney({ cleanupTimeoutMs: 50, dependencies, timeoutMs: 500 }), (error) => {
    assert.match(error.message, /primary journey failure/);
    assert.match(error.message, /context cleanup failed/);
    assert.match(error.message, /browser cleanup failed/);
    assert.match(error.message, /backend cleanup failed/);
    return true;
  });

  assert.deepEqual(
    events.filter((event) => event.endsWith(':close') && event !== 'backend:close'),
    ['context:close', 'browser:close']
  );
  assert.equal(events.includes('preview:SIGTERM'), true);
  assert.equal(events.includes('preview:SIGKILL'), true);
  assert.equal(events.includes('backend:close'), true);
  assert.equal(events.at(-1), 'temp:remove');
});

test('a preview process error fails the journey and still tears down owned resources', async () => {
  const events = [];
  const { dependencies, preview } = createSuccessfulDependencies(events, {
    spawnPreview: () => {
      queueMicrotask(() => preview.emit('error', new Error('preview spawn failed')));
      return preview;
    },
  });

  await assert.rejects(
    executeProjectFileJourney({ cleanupTimeoutMs: 50, dependencies, timeoutMs: 500 }),
    /preview spawn failed/
  );

  assert.equal(events.includes('preview:SIGTERM'), true);
  assert.equal(events.includes('backend:close'), true);
  assert.equal(events.at(-1), 'temp:remove');
});

test('a browser error raised during teardown prevents a success result', async () => {
  const events = [];
  const { dependencies } = createSuccessfulDependencies(events, {
    launchBrowser: ({ errors }) => ({
      close: () => {
        events.push('browser:close');
        errors.push(new Error('late browser error'));
      },
    }),
  });

  await assert.rejects(
    executeProjectFileJourney({ cleanupTimeoutMs: 50, dependencies, timeoutMs: 500 }),
    /late browser error/
  );

  assert.equal(events.at(-1), 'temp:remove');
});

test('import waives only a missing archived video probe body cancellation after that request received its expected response', async () => {
  const page = new EventEmitter();
  const errors = [];
  await observeBrowserErrors(page, 'import', errors);
  const url = 'http://localhost/api/v1/videos/i/fixture-video-001.mp4';
  const request = (target, errorText) => ({
    url: () => target,
    failure: () => ({ errorText }),
  });
  const missing = request(url, 'net::ERR_ABORTED');
  page.emit('requestfailed', missing);
  assert.equal(errors.length, 1, 'An abort without a known missing response remains critical');
  page.emit('response', { url: () => url, status: () => 404, request: () => missing });
  page.emit('requestfailed', missing);
  assert.equal(errors.length, 1);
  page.emit('requestfailed', request(url, 'net::ERR_ABORTED'));
  page.emit('requestfailed', request(url, 'net::ERR_CONNECTION_REFUSED'));
  page.emit('requestfailed', request(`${url}/full`, 'net::ERR_ABORTED'));
  assert.equal(errors.length, 4, 'Another request, transport failure and media-content cancellation remain critical');
});
