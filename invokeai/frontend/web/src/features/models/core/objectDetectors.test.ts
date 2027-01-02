import { describe, expect, it } from 'vitest';

import {
  carryDetectLabels,
  pickDefaultObjectDetector,
  resolveObjectDetector,
  type ObjectDetectorRef,
} from './objectDetectors';

const detector: ObjectDetectorRef = {
  base: 'any',
  hash: 'h',
  key: 'k',
  labels: ['face', 'Hand'],
  name: 'Faces',
  type: 'object_detector',
};

describe('object detector choice', () => {
  const model = (key: string, name: string, labels: string[] | null, type = 'object_detector') =>
    ({ base: 'any', hash: 'h', key, labels, name, type }) as never;

  it('defaults to the first by name with a class list, else the first', () => {
    const text = model('t', 'Alpha', null);
    expect(pickDefaultObjectDetector([model('z', 'Zeta', ['a']), text, model('b', 'Beta', ['b'])])?.key).toBe('b');
    expect(pickDefaultObjectDetector([model('z', 'Zeta', null), text])?.key).toBe('t');
    expect(pickDefaultObjectDetector([])).toBeNull();
  });

  it('prefers SAM 3 over other text detectors, but not over a class list', () => {
    const text = model('t', 'Alpha', null);
    const sam3 = model('s', 'SAM 3', null, 'sam3');
    expect(pickDefaultObjectDetector([text, sam3])).toMatchObject({ key: 's', labels: null, type: 'sam3' });
    expect(pickDefaultObjectDetector([text, sam3, model('z', 'Zeta', ['a'])])?.key).toBe('z');
  });

  it('keeps the same detector object until its record changes, and drops an uninstalled one', () => {
    const record = model('k', 'Faces', ['face', 'Hand']);
    expect(resolveObjectDetector(detector, [record])).toBe(detector);
    expect(resolveObjectDetector(detector, [model('k', 'Faces', ['face'])])?.labels).toEqual(['face']);
    expect(resolveObjectDetector(detector, [])).toBeNull();
  });

  it('finds a reinstalled detector again by its file hash', () => {
    const reinstalled = model('new-key', 'Faces', ['face', 'Hand']);
    expect(resolveObjectDetector(detector, [reinstalled])).toMatchObject({ key: 'new-key', name: 'Faces' });
    expect(resolveObjectDetector({ ...detector, hash: 'other' }, [reinstalled])).toBeNull();
  });

  it('carries picked classes over by name, in the new spelling', () => {
    expect(carryDetectLabels(['Face', 'dog'], detector)).toEqual(['face']);
    expect(carryDetectLabels(['face'], { ...detector, labels: null })).toEqual([]);
  });
});
