/** Object detectors as graphs name them: which installed model finds things, and what it can be asked for. */

/** An installed object detector, as graphs name it, with the classes it knows. */
export interface ObjectDetectorRef {
  key: string;
  hash: string;
  name: string;
  base: string;
  type: 'object_detector' | 'sam3';
  /** Null when the detector finds what a text describes instead of fixed classes. */
  labels: readonly string[] | null;
}

/** What a model record says about a detector; any `ModelConfig` fits. */
export interface ObjectDetectorModel {
  key: string;
  hash: string;
  name: string;
  base: string;
  type: string;
  labels?: unknown;
  is_missing?: boolean;
}

/** The most objects one detection returns, best score first. */
export const DETECT_MAX_OBJECTS = 32;

export const isObjectDetectorModel = (model: Pick<ObjectDetectorModel, 'type'>): boolean =>
  model.type === 'object_detector' || model.type === 'sam3';

export const toObjectDetectorRef = (model: ObjectDetectorModel): ObjectDetectorRef => {
  const known = Array.isArray(model.labels)
    ? model.labels.filter((label): label is string => typeof label === 'string')
    : [];
  // The node splits its labels at commas, so a class whose name holds one could never be asked for.
  const labels = known.filter((label) => !label.includes(','));
  return {
    base: model.base,
    hash: model.hash,
    key: model.key,
    labels: known.length > 0 ? labels : null,
    name: model.name,
    type: model.type === 'sam3' ? 'sam3' : 'object_detector',
  };
};

const installedDetectors = (models: readonly ObjectDetectorModel[]): ObjectDetectorModel[] =>
  models.filter((model) => isObjectDetectorModel(model) && !model.is_missing);

/** The first installed detector by name that has a class list, else a SAM 3 model, else the first installed one. */
export const pickDefaultObjectDetector = (models: readonly ObjectDetectorModel[]): ObjectDetectorRef | null => {
  const detectors = installedDetectors(models)
    .sort((left, right) => left.name.localeCompare(right.name))
    .map(toObjectDetectorRef);
  return (
    detectors.find((detector) => detector.labels !== null) ??
    detectors.find((detector) => detector.type === 'sam3') ??
    detectors[0] ??
    null
  );
};

/** SAM 3's masks are outlines already, so there is nothing for Segment Anything to trace. */
export const isSam3Detector = (detector: ObjectDetectorRef | null): boolean => detector?.type === 'sam3';

const isSameDetector = (left: ObjectDetectorRef, right: ObjectDetectorRef): boolean =>
  left.key === right.key && left.hash === right.hash && JSON.stringify(left.labels) === JSON.stringify(right.labels);

/** The detector as the library has it now (the same object while unchanged), or null once it is gone. */
export const resolveObjectDetector = (
  detector: ObjectDetectorRef,
  models: readonly ObjectDetectorModel[]
): ObjectDetectorRef | null => {
  const installed = installedDetectors(models);
  // Reinstalling gives a model a new key but the same file hash, so it is found again by that.
  const model =
    installed.find((candidate) => candidate.key === detector.key) ??
    installed.find(
      (candidate) => candidate.hash === detector.hash && candidate.type === detector.type && detector.hash !== ''
    );
  if (!model) {
    return null;
  }
  const current = toObjectDetectorRef(model);
  return isSameDetector(current, detector) ? detector : current;
};

/** The picked classes the detector also has, in its spelling. A text detector has none. */
export const carryDetectLabels = (labels: readonly string[], detector: ObjectDetectorRef): string[] => {
  const known = new Map((detector.labels ?? []).map((label) => [label.toLowerCase(), label]));
  return labels.flatMap((label) => known.get(label.toLowerCase()) ?? []);
};

/** The picked classes in the detector's spelling, once each. A class it does not have stays as picked. */
export const spellDetectLabels = (labels: readonly string[], detector: ObjectDetectorRef): string[] => {
  const known = new Map((detector.labels ?? []).map((label) => [label.toLowerCase(), label]));
  return [...new Set(labels.map((label) => known.get(label.toLowerCase()) ?? label))];
};

/** What a text detector is asked to find: its comma-separated phrases, without the empty ones. */
export const parseDetectPhrases = (text: string): string[] =>
  text
    .split(',')
    .map((part) => part.replace(/\./g, '').trim())
    .filter((part) => part !== '');
