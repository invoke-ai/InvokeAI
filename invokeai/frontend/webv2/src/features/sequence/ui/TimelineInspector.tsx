import type { BlendingType, Clip, Region, SequenceDocument, Transition } from '@features/sequence/core/document';
import type { EditResult } from '@features/sequence/core/edits';
import type { FrameRate } from '@features/sequence/core/ticks';
import type { ChangeEvent, KeyboardEvent } from 'react';

import { Stack, Text, Textarea } from '@chakra-ui/react';
import { BLENDING_TYPES, isBlending } from '@features/sequence/core/document';
import {
  GAIN_DB_RANGE,
  setClipSound,
  setRegionEdge,
  setRegionPrompt,
  setSegmentPrompt,
  setTransitionDuration,
  setTransitionType,
  soundBlend,
  soundClipOf,
  transitionDurationBounds,
} from '@features/sequence/core/edits';
import { promptAt } from '@features/sequence/core/regions';
import { moveSpanEdge } from '@features/sequence/core/timelineGesture';
import { formatTimecode } from '@features/sequence/core/timelineScale';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { ScrubberField, type ScrubberScale } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { SparklesIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { TimecodeField } from './EdgeFields';
import { useRegenerateSpan } from './regionActions';
import { useSequenceGeneration } from './SequenceProjectContext';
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
      aria-label={selected ? t(`widgets.timeline.inspector.${selected.kind}`) : t('widgets.timeline.span.title')}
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
    ({ id }: { id: string }, at: number) =>
      edit((doc) => {
        // Typed past either end, the duration stops there, as a dragged region edge does.
        const bounds = transitionDurationBounds(doc, id);
        return setTransitionDuration(doc, id, bounds ? Math.min(bounds.max, Math.max(bounds.min, at)) : at);
      }),
    [edit]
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
  const regionId = region.id;
  // What a segment without its own prompt runs on.
  const { videoValues } = useSequenceGeneration();
  const fallbackPrompt = region.prompt.trim() || (videoValues?.positivePrompt ?? '');
  const regionPrompt = useCallback(
    (prompt: string) => (doc: SequenceDocument) => setRegionPrompt(doc, regionId, prompt),
    [regionId]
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
      <PromptField
        helpText={t('widgets.timeline.region.promptHint')}
        label={t('widgets.timeline.region.promptTitle')}
        rows={4}
        toCommand={regionPrompt}
        value={region.prompt}
      />
      {/* A segment's own prompt wins over the region's for its run; one segment just has the region's. */}
      {region.segments.length > 1
        ? region.segments.map((segment, index) => (
            <SegmentPromptField
              key={segment.id}
              label={t('widgets.timeline.region.segment', { index: index + 1 })}
              placeholder={fallbackPrompt}
              regionId={regionId}
              segment={segment}
            />
          ))
        : null}
    </>
  );
};

const SegmentPromptField = ({
  label,
  placeholder,
  regionId,
  segment,
}: {
  label: string;
  placeholder: string;
  regionId: string;
  segment: Region['segments'][number];
}) => {
  const segmentId = segment.id;
  const toCommand = useCallback(
    (prompt: string) => (doc: SequenceDocument) => setSegmentPrompt(doc, regionId, segmentId, prompt),
    [regionId, segmentId]
  );
  return (
    <PromptField label={label} placeholder={placeholder} rows={2} toCommand={toCommand} value={segment.prompt ?? ''} />
  );
};

/**
 * A prompt whose typed text shows over the saved one until it is committed: on blur, or when the field goes with the
 * selection, but not onto a document loaded since. Escape reverts it.
 */
const PromptField = ({
  helpText,
  label,
  placeholder,
  rows,
  toCommand,
  value,
}: {
  helpText?: string;
  label: string;
  placeholder?: string;
  rows: number;
  toCommand: (prompt: string) => (doc: SequenceDocument) => EditResult;
  value: string;
}) => {
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const [draft, setDraft] = useState<string | null>(null);
  // Taken as it is typed, so the ref below never changes and runs only on unmount.
  const pending = useRef<{ commit: () => void; loads: number } | null>(null);
  const handleChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) => {
      const command = toCommand(event.currentTarget.value.trim());
      // An unchanged prompt makes no edit: the store leaves history alone.
      pending.current = { commit: () => edit(command), loads: store.getSnapshot().loads };
      setDraft(event.currentTarget.value);
    },
    [edit, store, toCommand]
  );
  const textareaRef = useCallback(
    (_textarea: HTMLTextAreaElement) => () => {
      const typed = pending.current;
      pending.current = null;
      if (typed && typed.loads === store.getSnapshot().loads) {
        typed.commit();
      }
    },
    [store]
  );
  const handleBlur = useCallback(() => {
    pending.current?.commit();
    pending.current = null;
    setDraft(null);
  }, []);
  const handleKeyDown = useCallback((event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      pending.current = null;
      setDraft(null);
      event.currentTarget.blur();
    }
  }, []);

  return (
    <Field helpText={helpText} label={label}>
      <Textarea
        ref={textareaRef}
        placeholder={placeholder}
        rows={rows}
        value={draft ?? value}
        onBlur={handleBlur}
        onChange={handleChange}
        onKeyDown={handleKeyDown}
      />
    </Field>
  );
};

/**
 * The range span's edges, the prompt its new region runs on, and its Regenerate selection, as in the span's menu. The
 * prompt is kept on the span (view state), so a range picked anew starts without one.
 */
const SelectionFields = ({ fps }: { fps: FrameRate }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const span = useTimeline((state) => state.span!, Object.is);
  const document = useTimeline((state) => state.document, Object.is);
  const mediaTicks = useTimeline((state) => state.mediaTicks, Object.is);
  const { videoValues } = useSequenceGeneration();
  const { plan, run } = useRegenerateSpan();
  const planned = useMemo(() => plan(document, span, mediaTicks), [document, mediaTicks, plan, span]);
  const panelPrompt = videoValues?.positivePrompt ?? '';
  const region = document.regions.find((candidate) => candidate.id === span.itemId);
  const placeholder = region ? promptAt(region, span.start, panelPrompt) : panelPrompt;
  const [draft, setDraft] = useState<string | null>(null);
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
  const { itemId } = span;
  // Taken as it is typed, so it is committed on unmount (inspector hidden, span cleared or moved) as well as on blur.
  const pending = useRef<string | null>(null);
  /** The span as it now is, with what is typed; null once it is gone or on another item, so nothing lands there. */
  const typed = useCallback(() => {
    const current = store.getSnapshot().span;
    if (current?.itemId !== itemId) {
      return null;
    }
    return pending.current === null ? current : { ...current, prompt: pending.current };
  }, [itemId, store]);
  const commit = useCallback(() => {
    const next = pending.current === null ? null : typed();
    pending.current = null;
    if (next) {
      store.setSpan(next);
    }
  }, [store, typed]);
  const textareaRef = useCallback((_textarea: HTMLTextAreaElement) => commit, [commit]);
  const handleChange = useCallback((event: ChangeEvent<HTMLTextAreaElement>) => {
    pending.current = event.currentTarget.value;
    setDraft(event.currentTarget.value);
  }, []);
  const handleBlur = useCallback(() => {
    commit();
    setDraft(null);
  }, [commit]);
  const handleKeyDown = useCallback((event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      pending.current = null;
      setDraft(null);
      event.currentTarget.blur();
    }
  }, []);
  const regenerate = useCallback(() => {
    const next = typed();
    if (next) {
      void run(next);
    }
  }, [run, typed]);

  return (
    <Stack aria-label={t('widgets.timeline.span.title')} gap="3" role="group">
      <Text fontSize="lg" fontWeight="semibold">
        {t('widgets.timeline.span.title')}
      </Text>
      {(['start', 'end'] as const).map((edge) => (
        <Field key={edge} label={t(`widgets.timeline.edges.selection.${edge}`)}>
          <TimecodeField
            fps={fps}
            label={t(`widgets.timeline.edges.selection.${edge}`)}
            target={targets[edge]}
            ticks={span[edge]}
            onCommit={commitEdge}
          />
        </Field>
      ))}
      <Field label={t('widgets.timeline.span.promptTitle')}>
        <Textarea
          ref={textareaRef}
          // What the range's Prompt… focuses.
          data-selection-prompt=""
          placeholder={placeholder}
          rows={4}
          value={draft ?? span.prompt ?? ''}
          onBlur={handleBlur}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
        />
      </Field>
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
