import type { BlendingType, Clip, Region, Transition } from '@features/sequence/core/document';
import type { FrameRate } from '@features/sequence/core/ticks';

import { Stack, Text } from '@chakra-ui/react';
import { BLENDING_TYPES, isBlending } from '@features/sequence/core/document';
import {
  fitTransitionDuration,
  GAIN_DB_RANGE,
  setClipSound,
  setRegionEdge,
  setTransitionDuration,
  setTransitionType,
  soundBlend,
  soundClipOf,
} from '@features/sequence/core/edits';
import { moveSpanEdge } from '@features/sequence/core/timelineGesture';
import { formatTimecode } from '@features/sequence/core/timelineScale';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { ScrubberField, type ScrubberScale } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { toaster } from '@platform/ui/toaster';
import { SparklesIcon } from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { TimecodeField } from './EdgeFields';
import { useRegenerateSpan } from './regionActions';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

/** Edits the selected clip's sound, transition or region beside the monitor. */
export const TimelineInspector = () => {
  const { t } = useTranslation();
  const shown = useTimeline((state) => state.inspector);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const selected = useTimeline(({ document: doc, selectedId }) => {
    const clip = doc.clips.find((candidate) => candidate.id === selectedId);
    if (clip) {
      const sound = soundClipOf(doc, clip);
      return { blend: sound && soundBlend(doc, sound), clip, kind: 'clip' as const, sound };
    }
    const transition = doc.transitions.find((candidate) => candidate.id === selectedId);
    const from = doc.clips.find((candidate) => candidate.id === transition?.fromClipId);
    const to = doc.clips.find((candidate) => candidate.id === transition?.toClipId);
    if (transition && from && to) {
      return { kind: 'transition' as const, transition };
    }
    const region = doc.regions.find((candidate) => candidate.id === selectedId);
    return region ? { kind: 'region' as const, region } : null;
  });
  const spanItemId = useTimeline((state) => state.span?.itemId);
  if (!shown || !(selected || spanItemId) || !fps) {
    return null;
  }
  return (
    <Stack
      aria-label={t(`widgets.timeline.inspector.${selected ? selected.kind : 'toggle'}`)}
      borderColor="border.subtle"
      borderLeftWidth="1px"
      flex="none"
      gap="3"
      overflowY="auto"
      p="3"
      role="group"
      w="64"
    >
      {spanItemId ? <SelectionFields key={`selection:${spanItemId}`} fps={fps} /> : null}
      {selected ? (
        <Text fontSize="lg" fontWeight="semibold">
          {t(`widgets.timeline.inspector.${selected.kind}`)}
        </Text>
      ) : null}
      {!selected ? null : selected.kind === 'clip' ? (
        <ClipSound
          key={selected.clip.id}
          blend={selected.blend}
          clip={selected.clip}
          fps={fps}
          sound={selected.sound}
        />
      ) : selected.kind === 'transition' ? (
        <TransitionFields key={selected.transition.id} fps={fps} transition={selected.transition} />
      ) : (
        <RegionFields key={selected.region.id} fps={fps} region={selected.region} />
      )}
    </Stack>
  );
};

type FadeTarget = { id: string; fade: 'fadeIn' | 'fadeOut' };

/** Gain (dB) to track position: 0 dB two thirds along, about as many dB per pixel either side of it, -60..-12 dB squeezed. */
const GAIN_POINTS: readonly (readonly [number, number])[] = [
  [GAIN_DB_RANGE.min, 0],
  [-12, 0.4],
  [0, 2 / 3],
  [GAIN_DB_RANGE.max, 1],
];
/** Straight between the points; the end segments run on past them, so a drag beyond either end keeps increasing. */
const piecewise = (x: number, from: 0 | 1): number => {
  const to = 1 - from;
  const above = GAIN_POINTS.findIndex((point) => x < point[from]);
  const index = above === -1 ? GAIN_POINTS.length - 2 : Math.max(0, above - 1);
  const [a, b] = [GAIN_POINTS.at(index)!, GAIN_POINTS.at(index + 1)!];
  return a[to] + ((x - a[from]) / (b[from] - a[from])) * (b[to] - a[to]);
};
const GAIN_SCALE: ScrubberScale = { fromTrack: (track) => piecewise(track, 1), toTrack: (db) => piecewise(db, 0) };

const ClipSound = ({
  blend,
  clip,
  fps,
  sound,
}: {
  blend: ReturnType<typeof soundBlend> | undefined;
  clip: Clip;
  fps: FrameRate;
  sound: Clip | undefined;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  // A drag shows its value as it goes and becomes one edit when it ends.
  const [draftGain, setDraftGain] = useState<number | null>(null);
  const store = useTimelineStore();
  // The field keeps the handler a value was typed with and commits it on unmount; not onto a document loaded since.
  const loads = useTimeline((state) => state.loads);
  const commitGain = useCallback(
    (gainDb: number) => {
      setDraftGain(null);
      if (store.getSnapshot().loads === loads) {
        edit((doc) => setClipSound(doc, clip.id, { gainDb }));
      }
    },
    [clip.id, edit, loads, store]
  );
  const commitFade = useCallback(
    ({ fade, id }: FadeTarget, at: number) => edit((doc) => setClipSound(doc, id, { [fade]: at })),
    [edit]
  );
  const formatGain = useCallback((value: number) => t('widgets.timeline.inspector.gainValue', { value }), [t]);
  const soundId = sound?.id ?? '';
  const fadeTargets = useMemo(
    () => ({ fadeIn: { fade: 'fadeIn', id: soundId }, fadeOut: { fade: 'fadeOut', id: soundId } }) as const,
    [soundId]
  );

  if (!sound) {
    return (
      <Text color="fg.muted" fontSize="sm">
        {t('widgets.timeline.inspector.noSound')}
      </Text>
    );
  }
  return (
    <>
      {sound !== clip ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.timeline.inspector.linkedSound')}
        </Text>
      ) : null}
      <ScrubberField
        commitTypedOnUnmount
        defaultValue={0}
        formatValue={formatGain}
        label={t('widgets.timeline.inspector.gain')}
        max={GAIN_DB_RANGE.max}
        min={GAIN_DB_RANGE.min}
        scale={GAIN_SCALE}
        step={0.5}
        value={draftGain ?? sound.gainDb ?? 0}
        onChange={setDraftGain}
        onChangeEnd={commitGain}
      />
      {(['fadeIn', 'fadeOut'] as const).map((fade) => (
        <Field
          key={fade}
          helpText={blend?.[fade] === undefined ? undefined : t('widgets.timeline.inspector.fadeByTransition')}
          label={t(`widgets.timeline.inspector.${fade}`)}
        >
          <TimecodeField
            disabled={blend?.[fade] !== undefined}
            fps={fps}
            label={t(`widgets.timeline.inspector.${fade}`)}
            target={fadeTargets[fade]}
            ticks={blend?.[fade] ?? sound[fade] ?? 0}
            onCommit={commitFade}
          />
        </Field>
      ))}
    </>
  );
};

const TransitionFields = ({ fps, transition }: { fps: FrameRate; transition: Transition }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const typeOptions = useMemo(
    () => BLENDING_TYPES.map((value) => ({ label: t(`widgets.timeline.transitionTypes.${value}`), value })),
    [t]
  );
  const setType = useCallback(
    (type: string) => edit((doc) => setTransitionType(doc, transition.id, type as BlendingType)),
    [edit, transition.id]
  );
  const target = useMemo(() => ({ id: transition.id }), [transition.id]);
  const commitDuration = useCallback(
    ({ id }: { id: string }, at: number) => {
      const fit = fitTransitionDuration(store.getSnapshot().document, id, at);
      const refused = edit((doc) => setTransitionDuration(doc, id, fit?.duration ?? at));
      // It stops where something is in the way, as a dragged region edge does, but a typed value left unmet says why.
      if (!refused && fit?.stopped) {
        toaster.create({
          description: t(
            `widgets.timeline.notices.${at < fit.duration ? 'slideBackDescription' : 'invalidDescription'}`
          ),
          title: t('widgets.timeline.notices.invalid'),
          type: 'warning',
        });
      }
    },
    [edit, store, t]
  );

  if (!isBlending(transition)) {
    return (
      <>
        <Text fontSize="sm">{t(`widgets.timeline.transitionTypes.${transition.type}`)}</Text>
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.timeline.inspector.generatedDuration', { duration: formatTimecode(transition.duration, fps) })}
        </Text>
      </>
    );
  }
  return (
    <>
      <Field label={t('widgets.timeline.inspector.type')}>
        <SegmentedControl
          ariaLabel={t('widgets.timeline.inspector.type')}
          options={typeOptions}
          value={transition.type}
          onChange={setType}
        />
      </Field>
      <Field label={t('widgets.timeline.inspector.duration')}>
        <TimecodeField
          fps={fps}
          label={t('widgets.timeline.inspector.duration')}
          target={target}
          ticks={transition.duration}
          onCommit={commitDuration}
        />
      </Field>
    </>
  );
};

type RegionEdge = { id: string; edge: 'start' | 'end' };

const RegionFields = ({ fps, region }: { fps: FrameRate; region: Region }) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const commitEdge = useCallback(
    ({ edge, id }: RegionEdge, at: number) => edit((doc) => setRegionEdge(doc, id, edge, at)),
    [edit]
  );
  const edges = { end: region.start + region.duration, start: region.start };
  const targets = useMemo(
    () => ({ end: { edge: 'end', id: region.id }, start: { edge: 'start', id: region.id } }) as const,
    [region.id]
  );

  return (
    <>
      {(['start', 'end'] as const).map((edge) => (
        <Field key={edge} label={t(`widgets.timeline.inspector.${edge}`)}>
          <TimecodeField
            fps={fps}
            label={t(`widgets.timeline.inspector.${edge}`)}
            target={targets[edge]}
            ticks={edges[edge]}
            onCommit={commitEdge}
          />
        </Field>
      ))}
    </>
  );
};

/**
 * The range span's edges and its Regenerate selection, as in the span's menu. The new region runs on the settings and
 * prompt of the region the span is on, else on the Video panel's.
 */
const SelectionFields = ({ fps }: { fps: FrameRate }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const span = useTimeline((state) => state.span!, Object.is);
  const document = useTimeline((state) => state.document, Object.is);
  const mediaTicks = useTimeline((state) => state.mediaTicks, Object.is);
  const { plan, run } = useRegenerateSpan();
  const planned = useMemo(() => plan(document, span, mediaTicks), [document, mediaTicks, plan, span]);
  const targets = useMemo(
    () => ({ end: { edge: 'end', id: span.itemId }, start: { edge: 'start', id: span.itemId } }) as const,
    [span.itemId]
  );
  const commitEdge = useCallback(
    ({ edge, id }: { edge: 'start' | 'end'; id: string }, at: number) => {
      const { document: doc, span: current } = store.getSnapshot();
      if (current?.itemId === id) {
        store.setSpan(moveSpanEdge(doc, current, edge, at));
      }
    },
    [store]
  );
  const regenerate = useCallback(() => {
    const current = store.getSnapshot().span;
    if (current) {
      void run(current);
    }
  }, [run, store]);

  return (
    <Stack aria-label={t('widgets.timeline.span.title')} gap="3" role="group">
      <Text fontSize="lg" fontWeight="semibold">
        {t('widgets.timeline.span.title')}
      </Text>
      {(['start', 'end'] as const).map((edge) => (
        <Field key={edge} label={t(`widgets.timeline.inspector.selection.${edge}`)}>
          <TimecodeField
            fps={fps}
            label={t(`widgets.timeline.inspector.selection.${edge}`)}
            target={targets[edge]}
            ticks={span[edge]}
            onCommit={commitEdge}
          />
        </Field>
      ))}
      <Button
        size="xs"
        unavailableReason={'reason' in planned ? planned.reason : undefined}
        variant="outline"
        onClick={regenerate}
      >
        <SparklesIcon />
        {t('widgets.timeline.span.regenerate')}
      </Button>
    </Stack>
  );
};
