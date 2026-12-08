import { toaster } from '@platform/ui';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { startProjectFileReport } from './projectFileToasts';

vi.mock('@platform/ui', async () => {
  const { createToaster } = await import('@chakra-ui/react');

  return { toaster: createToaster({ overlap: true }) };
});

const t = (key: string, options?: Record<string, unknown>): string =>
  options === undefined ? key : `${key}(${JSON.stringify(options)})`;

const issues = {
  boardIssues: [],
  boardItemIssues: [],
  documentReferenceIssues: [],
};

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  toaster.remove();
  vi.clearAllTimers();
  vi.useRealTimers();
});

describe('startProjectFileReport', () => {
  it('opens one toast that cannot expire while the transfer runs', () => {
    startProjectFileReport(t, 'projects.exporting');

    expect(toaster.getVisibleToasts()).toHaveLength(1);
    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      duration: Number.POSITIVE_INFINITY,
      title: 'projects.exporting',
      type: 'loading',
    });
  });

  it('replaces the loading toast with a foreground result', () => {
    const report = startProjectFileReport(t, 'projects.exporting');
    const loadingId = toaster.getVisibleToasts()[0]!.id!;

    report.report({ completed: 1, phase: 'bundling', total: 3 });
    report.report({ completed: 2, phase: 'bundling', total: 3 });

    const otherId = toaster.create({
      title: 'Other notification',
      type: 'success',
    });

    expect(toaster.getVisibleToasts()[0]?.id).toBe(otherId);

    report.succeed('projects.exported', issues);
    report.report({ completed: 3, phase: 'bundling', total: 3 });
    vi.advanceTimersByTime(500);

    const result = toaster.getVisibleToasts()[0];

    expect(result).toMatchObject({
      title: 'projects.exported',
      type: 'success',
    });
    expect(result?.id).not.toBe(loadingId);
    expect(result?.duration).not.toBe(Number.POSITIVE_INFINITY);
    expect(result?.description).toBeUndefined();

    expect(toaster.getVisibleToasts().find((toast) => toast.id === loadingId)).toMatchObject({
      message: 'DISMISS',
    });

    // Without a mounted toast actor, complete the removal explicitly.
    toaster.remove(loadingId);

    expect(toaster.getVisibleToasts().map((toast) => toast.title)).toEqual(['projects.exported', 'Other notification']);
  });

  it('does not recreate a manually closed loading toast during progress', () => {
    const report = startProjectFileReport(t, 'projects.exporting');
    const loadingId = toaster.getVisibleToasts()[0]!.id!;

    toaster.dismiss(loadingId);
    toaster.remove(loadingId);

    report.report({ completed: 1, phase: 'bundling', total: 3 });
    expect(toaster.getVisibleToasts()).toEqual([]);

    report.report({ completed: 2, phase: 'bundling', total: 3 });
    vi.advanceTimersByTime(500);
    expect(toaster.getVisibleToasts()).toEqual([]);

    report.succeed('projects.exported', issues);

    expect(toaster.getVisibleToasts()).toHaveLength(1);
    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      title: 'projects.exported',
      type: 'success',
    });
  });

  it('redraws at most once per interval while assets settle', () => {
    const report = startProjectFileReport(t, 'projects.exporting');
    const loadingId = toaster.getVisibleToasts()[0]!.id!;

    report.report({ completed: 1, phase: 'bundling', total: 300 });
    report.report({ completed: 2, phase: 'bundling', total: 300 });
    report.report({ completed: 3, phase: 'bundling', total: 300 });

    expect(toaster.getVisibleToasts()).toHaveLength(1);
    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      id: loadingId,
      title: 'projects.exporting',
      type: 'loading',
      duration: Number.POSITIVE_INFINITY,
      description: 'projects.file.bundlingProgress({"completed":1,"total":300})',
    });

    vi.advanceTimersByTime(500);

    expect(toaster.getVisibleToasts()).toHaveLength(1);
    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      id: loadingId,
      description: 'projects.file.bundlingProgress({"completed":3,"total":300})',
    });
  });

  it('counts assets while bundling and stops counting while packing', () => {
    const report = startProjectFileReport(t, 'projects.exporting');

    report.report({ completed: 2, phase: 'bundling', total: 7 });

    expect(toaster.getVisibleToasts()[0]?.description).toBe(
      'projects.file.bundlingProgress({"completed":2,"total":7})'
    );

    vi.advanceTimersByTime(500);
    report.report({ completed: 7, phase: 'packing', total: 7 });

    expect(toaster.getVisibleToasts()[0]?.description).toBe('projects.file.packing');
  });

  it('does not take back a verdict it has already given', () => {
    const report = startProjectFileReport(t, 'projects.importing');

    report.succeed('projects.imported', issues);

    const settled = toaster.getVisibleToasts();

    report.fail('projects.importFailed', new Error('navigation blew up'));
    report.succeed('projects.imported', issues);

    expect(toaster.getVisibleToasts()).toEqual(settled);
    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      title: 'projects.imported',
      type: 'success',
    });
  });

  it('counts uploads on the way back in', () => {
    const report = startProjectFileReport(t, 'projects.importing');

    report.report({ completed: 1, phase: 'restoring', total: 4 });

    expect(toaster.getVisibleToasts()[0]?.description).toBe(
      'projects.file.restoringProgress({"completed":1,"total":4})'
    );
  });

  it('counts the boards moved into the project once the media is in', () => {
    const report = startProjectFileReport(t, 'projects.importing');

    report.report({ completed: 1, phase: 'placing-boards', total: 3 });

    expect(toaster.getVisibleToasts()[0]?.description).toBe(
      'projects.file.placingBoardsProgress({"completed":1,"total":3})'
    );
  });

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
    const report = startProjectFileReport(t, 'projects.exporting');

    report.succeed('projects.exported', {
      boardIssues: [],
      boardItemIssues: boardNames.map(issue),
      documentReferenceIssues: referenceNames.map(issue),
    });

    expect(toaster.getVisibleToasts()[0]).toMatchObject(expected);
  });

  it('leads with the boards that stayed in the Library, before the items that were lost', () => {
    const report = startProjectFileReport(t, 'projects.importing');

    report.succeed('projects.imported', {
      boardIssues: [{ name: 'Old' }],
      boardItemIssues: [{ kind: 'image', name: 'a.png', reason: 'upload-failed' }],
      documentReferenceIssues: [],
    });

    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      description: 'projects.file.unplacedBoards({"count":1}) projects.file.missingBoardItems({"count":1})',
      title: 'projects.imported',
      type: 'warning',
    });
  });

  it('explains why an unreadable project cannot be exported without the workspace', async () => {
    const { ProjectWorkspaceInseparableError } = await import('./projectFileErrors');
    const report = startProjectFileReport(t, 'projects.exporting', 'write');

    report.fail('projects.exportFailed', new ProjectWorkspaceInseparableError());

    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      description: 'projects.file.workspaceInseparable',
      type: 'error',
    });
  });

  it('translates a format error into its reason rather than its message', async () => {
    const { InvkFormatError } = await import('./invk/format');
    const report = startProjectFileReport(t, 'projects.importing');

    report.fail('projects.importFailed', new InvkFormatError('legacy-canvas-project'));

    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      description: 'projects.file.legacyCanvasProject',
      title: 'projects.importFailed',
      type: 'error',
    });
  });

  it('passes through the message of an error that is not ours', () => {
    const report = startProjectFileReport(t, 'projects.importing');

    report.fail('projects.importFailed', new Error('The server is on fire.'));

    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      description: 'The server is on fire.',
      type: 'error',
    });
  });

  it('takes the toast down without a verdict when there is no one left to tell', () => {
    const report = startProjectFileReport(t, 'projects.exporting');
    const loadingId = toaster.getVisibleToasts()[0]!.id!;

    report.report({ completed: 1, phase: 'bundling', total: 3 });
    report.report({ completed: 2, phase: 'bundling', total: 3 });

    report.dismiss();

    expect(toaster.getVisibleToasts()[0]).toMatchObject({
      id: loadingId,
      message: 'DISMISS',
    });

    toaster.remove(loadingId);

    report.report({ completed: 3, phase: 'bundling', total: 3 });
    report.fail('projects.exportFailed', new Error('cancelled'));
    report.succeed('projects.exported', issues);

    vi.advanceTimersByTime(500);

    expect(toaster.getVisibleToasts()).toEqual([]);
  });

  it('dismisses the result if the account is lost after settlement', () => {
    const report = startProjectFileReport(t, 'projects.importing');
    const loadingId = toaster.getVisibleToasts()[0]!.id!;

    report.succeed('projects.imported', issues);

    const resultId = toaster.getVisibleToasts()[0]!.id!;
    expect(resultId).not.toBe(loadingId);

    report.dismiss();

    expect(toaster.getVisibleToasts().find((toast) => toast.id === resultId)).toMatchObject({
      message: 'DISMISS',
    });
  });
});
