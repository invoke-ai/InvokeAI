import type { Clip, Keyframe, Region, SequenceDocument } from './document';

/** One second at 24 fps is 24 frames of 30 000 ticks. */
export const SECOND = 720_000;
export const FRAME_24 = 30_000;

export const makeClip = (id: string, overrides: Partial<Clip> = {}, stream: 'video' | 'audio' = 'video'): Clip => ({
  id,
  linkId: null,
  source: { in: 0, out: 2 * SECOND, stream, videoName: `${id}.mp4` },
  start: 0,
  trackId: stream === 'video' ? 'v1' : 'a1',
  ...overrides,
});

export const makeKeyframe = (id: string, at: number, link: Keyframe['link'] = null): Keyframe => ({
  at,
  id,
  image: { imageName: `${id}.png` },
  link,
  sourceChanged: false,
});

export const makeRegion = (id: string, overrides: Partial<Region> = {}): Region => {
  const region: Region = {
    attach: null,
    duration: 2 * SECOND,
    id,
    keyframes: [],
    kind: 'free',
    prompt: '',
    segments: [],
    settings: {},
    start: 0,
    trackId: 'v1',
    ...overrides,
  };
  const count = region.kind === 'free' && region.keyframes.length >= 2 ? region.keyframes.length - 1 : 1;
  return region.segments.length > 0
    ? region
    : {
        ...region,
        segments: Array.from({ length: count }, (_, index) => ({
          acceptedCandidateId: null,
          candidates: [],
          id: `${id}-seg${index}`,
          outOfDate: false,
          prompt: null,
        })),
      };
};

export const makeDocument = (overrides: Partial<SequenceDocument> = {}): SequenceDocument => ({
  clips: [],
  format: null,
  id: 'seq',
  inOut: null,
  regions: [],
  schemaVersion: 1,
  tracks: [
    { id: 'v1', kind: 'video', locked: false, name: 'V1', off: false, solo: false },
    { id: 'a1', kind: 'audio', locked: false, name: 'A1', off: false, solo: false },
  ],
  transitions: [],
  ...overrides,
});

export const FORMAT_24 = { fps: { den: 1, num: 24 }, height: 720, setById: 'first', width: 1280 };
