import type { Region, SequenceDocument } from './document';

type Candidate = Region['segments'][number]['candidates'][number];

/** JSON with object keys sorted, so documents built by edits and by the schema compare by content. */
const canonical = (value: unknown): string =>
  JSON.stringify(value, (_key, inner: unknown) =>
    inner && typeof inner === 'object' && !Array.isArray(inner)
      ? Object.fromEntries(Object.entries(inner).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
      : inner
  );

const withoutCandidates = (doc: SequenceDocument) =>
  canonical({
    ...doc,
    regions: doc.regions.map((region) => ({
      ...region,
      segments: region.segments.map(({ delivered: _delivered, ...segment }) => ({ ...segment, candidates: [] })),
    })),
  });

/**
 * The candidates `next` adds to `current` by segment, when that is its only difference; null for any other change.
 * Lets a run's results reach an open timeline without replacing its document and undo history.
 */
export const candidateArrivals = (
  current: SequenceDocument,
  next: SequenceDocument
): Map<string, Candidate[]> | null => {
  if (withoutCandidates(current) !== withoutCandidates(next)) {
    return null;
  }
  const before = new Map(
    current.regions.flatMap((region) => region.segments).map((segment) => [segment.id, segment.candidates])
  );
  const arrivals = new Map<string, Candidate[]>();
  for (const segment of next.regions.flatMap((region) => region.segments)) {
    const earlier = before.get(segment.id) ?? [];
    const ids = new Set(segment.candidates.map((candidate) => candidate.id));
    if (earlier.some((candidate) => !ids.has(candidate.id))) {
      return null;
    }
    const known = new Set(earlier.map((candidate) => candidate.id));
    const added = segment.candidates.filter((candidate) => !known.has(candidate.id));
    if (added.length > 0) {
      arrivals.set(segment.id, added);
    }
  }
  return arrivals;
};
