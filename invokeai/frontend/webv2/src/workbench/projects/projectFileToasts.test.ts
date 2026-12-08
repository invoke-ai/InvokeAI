import { beforeEach, describe, expect, it, vi } from 'vitest';

import type * as toastsModule from './projectFileToasts';

interface ToastOptions {
  description?: string;
  duration?: number;
  title?: string;
  type?: string;
}

const toaster = vi.hoisted(() => ({
  create: vi.fn((_options: ToastOptions): string => 'toast-1'),
  dismiss: vi.fn((_id: string) => undefined),
  update: vi.fn((_id: string, _options: ToastOptions) => undefined),
}));

vi.mock('@platform/ui', () => ({ toaster }));

let toasts: typeof toastsModule;

/** Stands in for i18next: echoes the key with its interpolations, so both are assertable. */
const t = (key: string, options?: Record<string, unknown>): string =>
  options === undefined ? key : `${key}(${JSON.stringify(options)})`;

beforeEach(async () => {
  vi.resetModules();
  vi.clearAllMocks();
  let nextId = 0;
  toaster.create.mockImplementation(() => `toast-${++nextId}`);
  toasts = await import('./projectFileToasts');
});

describe('startProjectFileReport', () => {
  it('opens one toast that cannot expire while the transfer runs', () => {
    toasts.startProjectFileReport(t, 'projects.exporting');

    expect(toaster.create).toHaveBeenCalledTimes(1);
    expect(toaster.create.mock.calls[0]![0]).toMatchObject({
      duration: Number.POSITIVE_INFINITY,
      title: 'projects.exporting',
      type: 'loading',
    });
  });

  it('updates one loading toast and replaces it with a result when the transfer completes', () => {
    vi.useFakeTimers();

    try {
      const report = toasts.startProjectFileReport(t, 'projects.exporting');

      report.report({ completed: 1, phase: 'bundling', total: 3 });
      report.report({ completed: 2, phase: 'bundling', total: 3 });

      expect(toaster.create).toHaveBeenCalledTimes(1);
      expect(toaster.update).toHaveBeenCalledTimes(1);
      expect(toaster.update).toHaveBeenCalledWith('toast-1', {
        description: 'projects.file.bundlingProgress({"completed":1,"total":3})',
      });

      report.succeed('projects.exported', { boardIssues: [], boardItemIssues: [], documentReferenceIssues: [] });
      report.report({ completed: 3, phase: 'bundling', total: 3 });
      vi.advanceTimersByTime(500);

      expect(toaster.dismiss).toHaveBeenCalledWith('toast-1');
      expect(toaster.create).toHaveBeenCalledTimes(2);
      expect(toaster.create).toHaveBeenLastCalledWith({
        title: 'projects.exported',
        type: 'success',
      });
      expect(toaster.update).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  /** Show the first progress update immediately and coalesce subsequent per-asset updates. */
  it('redraws at most once per interval while assets settle', () => {
    vi.useFakeTimers();

    try {
      const report = toasts.startProjectFileReport(t, 'projects.exporting');

      report.report({ completed: 1, phase: 'bundling', total: 300 });
      report.report({ completed: 2, phase: 'bundling', total: 300 });
      report.report({ completed: 3, phase: 'bundling', total: 300 });

      expect(toaster.update).toHaveBeenCalledTimes(1);
      expect(toaster.update.mock.calls[0]![1].description).toBe(
        'projects.file.bundlingProgress({"completed":1,"total":300})'
      );

      // Whatever the latest count is when the interval expires — never a stale one.
      vi.advanceTimersByTime(500);
      expect(toaster.update).toHaveBeenCalledTimes(2);
      expect(toaster.update.mock.calls[1]![1].description).toBe(
        'projects.file.bundlingProgress({"completed":3,"total":300})'
      );
    } finally {
      vi.useRealTimers();
    }
  });

  it('counts assets while bundling and stops counting while packing', () => {
    vi.useFakeTimers();

    try {
      const report = toasts.startProjectFileReport(t, 'projects.exporting');

      report.report({ completed: 2, phase: 'bundling', total: 7 });
      expect(toaster.update.mock.calls[0]![1].description).toBe(
        'projects.file.bundlingProgress({"completed":2,"total":7})'
      );

      vi.advanceTimersByTime(500);
      report.report({ completed: 7, phase: 'packing', total: 7 });
      expect(toaster.update.mock.calls[1]![1].description).toBe('projects.file.packing');
    } finally {
      vi.useRealTimers();
    }
  });

  /** Navigation failure after transfer cannot change its successful verdict. */
  it('does not take back a verdict it has already given', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.succeed('projects.imported', { boardIssues: [], boardItemIssues: [], documentReferenceIssues: [] });
    report.fail('projects.importFailed', new Error('navigation blew up'));

    report.succeed('projects.imported', { boardIssues: [], boardItemIssues: [], documentReferenceIssues: [] });

    expect(toaster.create).toHaveBeenCalledTimes(2);
    expect(toaster.dismiss).toHaveBeenCalledTimes(1);
    expect(toaster.create).toHaveBeenLastCalledWith({
      title: 'projects.imported',
      type: 'success',
    });
    expect(toaster.update).not.toHaveBeenCalled();
  });

  it('counts uploads on the way back in', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.report({ completed: 1, phase: 'restoring', total: 4 });

    expect(toaster.update.mock.calls[0]![1].description).toBe(
      'projects.file.restoringProgress({"completed":1,"total":4})'
    );
  });

  it('counts the boards moved into the project once the media is in', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.report({ completed: 1, phase: 'placing-boards', total: 3 });

    expect(toaster.update.mock.calls[0]![1].description).toBe(
      'projects.file.placingBoardsProgress({"completed":1,"total":3})'
    );
  });

  /** Count missing board media separately from missing document references. */
  it.each([
    ['nothing', [], [], { title: 'projects.exported', type: 'success' }],
    [
      'only document references',
      [],
      ['a.png', 'b.png'],
      { description: 'projects.file.missingReferences({"count":2})', title: 'projects.exported', type: 'warning' },
    ],
    [
      'only board items',
      ['unreferenced.png'],
      [],
      { description: 'projects.file.missingBoardItems({"count":1})', title: 'projects.exported', type: 'warning' },
    ],
    [
      'both, counted apart',
      ['clip.mp4'],
      ['a.png', 'b.png'],
      {
        description: 'projects.file.missingBoardItems({"count":1}) projects.file.missingReferences({"count":2})',
        title: 'projects.exported',
        type: 'warning',
      },
    ],
  ])('settles a run that lost %s', (_label, boardNames, referenceNames, expected) => {
    const issue = (name: string) => ({ kind: 'image' as const, name, reason: 'fetch-failed' as const });
    const report = toasts.startProjectFileReport(t, 'projects.exporting');

    report.succeed('projects.exported', {
      boardIssues: [],
      boardItemIssues: boardNames.map(issue),
      documentReferenceIssues: referenceNames.map(issue),
    });

    expect(toaster.dismiss).toHaveBeenCalledWith('toast-1');
    expect(toaster.create).toHaveBeenLastCalledWith(expected);
  });

  it('leads with the boards that stayed in the Library, before the items that were lost', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.succeed('projects.imported', {
      boardIssues: [{ name: 'Old' }],
      boardItemIssues: [{ kind: 'image', name: 'a.png', reason: 'upload-failed' }],
      documentReferenceIssues: [],
    });

    expect(toaster.create).toHaveBeenLastCalledWith({
      description: 'projects.file.unplacedBoards({"count":1}) projects.file.missingBoardItems({"count":1})',
      title: 'projects.imported',
      type: 'warning',
    });
  });

  it('explains why an unreadable project cannot be exported without the workspace', async () => {
    const { ProjectWorkspaceInseparableError } = await import('./projectFileErrors');
    const report = toasts.startProjectFileReport(t, 'projects.exporting', 'write');

    report.fail('projects.exportFailed', new ProjectWorkspaceInseparableError());

    expect(toaster.create.mock.calls.at(-1)![0]).toMatchObject({
      description: 'projects.file.workspaceInseparable',
      type: 'error',
    });
  });

  it('translates a format error into its reason rather than its message', async () => {
    const { InvkFormatError } = await import('./invk/format');
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.fail('projects.importFailed', new InvkFormatError('legacy-canvas-project'));

    expect(toaster.create).toHaveBeenLastCalledWith({
      description: 'projects.file.legacyCanvasProject',
      title: 'projects.importFailed',
      type: 'error',
    });
  });

  it('passes through the message of an error that is not ours', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.fail('projects.importFailed', new Error('The server is on fire.'));

    expect(toaster.create.mock.calls.at(-1)![0]).toMatchObject({
      description: 'The server is on fire.',
      type: 'error',
    });
  });

  it('takes the toast down without a verdict when there is no one left to tell', () => {
    vi.useFakeTimers();

    try {
      const report = toasts.startProjectFileReport(t, 'projects.exporting');

      report.report({ completed: 1, phase: 'bundling', total: 3 });
      report.report({ completed: 2, phase: 'bundling', total: 3 });

      expect(toaster.update).toHaveBeenCalledTimes(1);
      expect(vi.getTimerCount()).toBe(1);

      report.dismiss();

      expect(vi.getTimerCount()).toBe(0);

      report.report({ completed: 3, phase: 'bundling', total: 3 });
      report.fail('projects.exportFailed', new Error('cancelled'));
      report.succeed('projects.exported', { boardIssues: [], boardItemIssues: [], documentReferenceIssues: [] });

      vi.advanceTimersByTime(500);

      expect(toaster.dismiss).toHaveBeenCalledWith('toast-1');
      expect(toaster.create).toHaveBeenCalledTimes(1);
      expect(toaster.update).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('dismisses the result if the account is lost after settlement', () => {
    const report = toasts.startProjectFileReport(t, 'projects.importing');

    report.succeed('projects.imported', { boardIssues: [], boardItemIssues: [], documentReferenceIssues: [] });
    report.dismiss();

    expect(toaster.dismiss.mock.calls).toEqual([['toast-1'], ['toast-2']]);
  });
});
