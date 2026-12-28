import { reactCompilerPreset } from '@vitejs/plugin-react';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';

const projectRoot = path.resolve(import.meta.dirname, '..');

const preset = reactCompilerPreset();
const [[compilerPath]] = preset.preset().plugins;
const codeFilter = preset.rolldown.filter.code;

// The build's own Babel, so the test needs no dependency of its own.
const { transformSync } = createRequire(import.meta.resolve('@rolldown/plugin-babel'))('@babel/core');

const isSkippedByCompiler = (filename, code) => {
  let isSkipped = false;
  const logger = {
    logEvent: (_filename, event) => {
      isSkipped ||= event.kind !== 'CompileSuccess';
    },
  };
  transformSync(code, {
    babelrc: false,
    code: false,
    configFile: false,
    filename,
    parserOpts: { plugins: ['typescript', 'jsx'] },
    plugins: [[compilerPath, { logger }]],
  });
  return isSkipped;
};

const readReactPerfFiles = () => {
  const config = readFileSync(path.join(projectRoot, '.oxlintrc.json'), 'utf8').replace(/^\s*\/\/.*$/gm, '');
  return JSON.parse(config)
    .overrides.filter(({ rules }) => 'react-perf/jsx-no-new-function-as-prop' in rules)
    .flatMap(({ files }) => files);
};

test('the react-perf rules cover exactly the components the React Compiler skips', () => {
  const skipped = readdirSync(path.join(projectRoot, 'src'), { recursive: true })
    .map((file) => `src/${file.replaceAll('\\', '/')}`)
    .filter((file) => file.endsWith('.tsx') && !file.endsWith('.test.tsx'))
    .filter((file) => {
      const code = readFileSync(path.join(projectRoot, file), 'utf8');
      return codeFilter.test(code) && isSkippedByCompiler(file, code);
    });

  assert.ok(skipped.length > 0);
  assert.deepEqual(readReactPerfFiles().sort(), skipped.sort());
});
