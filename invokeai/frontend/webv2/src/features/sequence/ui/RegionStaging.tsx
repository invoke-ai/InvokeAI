import type { Clip, Region } from '@features/sequence/core/document';

import { Badge, HStack, Icon, Image, Spinner, Text } from '@chakra-ui/react';
import { galleryItems } from '@features/gallery';
import { galleryVideoUrls } from '@features/gallery/utility';
import { acceptCandidate, discardCandidates } from '@features/sequence/core/edits';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { Button, IconButton } from '@platform/ui/Button';
import { toaster } from '@platform/ui/toaster';
import { CheckIcon, ChevronLeftIcon, ChevronRightIcon, RefreshCwIcon, SparklesIcon } from 'lucide-react';
import { useCallback, useEffect, useEffectEvent, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { panelMediaIgnored, useOneAtATime, useRegionGenerate, useSoundtrackGenerate } from './regionGeneration';
import { useRunProgress, useSequenceGeneration, useShownRun } from './SequenceProjectContext';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

/**
 * The selected region's Generate and, per segment, its candidates to step through, accept or discard; for a selected
 * video clip with a soundtrack, the same for its soundtrack.
 */
export const RegionStaging = () => {
  const region = useTimeline(
    (state) => state.document.regions.find((candidate) => candidate.id === state.selectedId),
    Object.is
  );
  const soundtracked = useTimeline(
    (state) => state.document.clips.find((candidate) => candidate.id === state.selectedId && candidate.soundtrack),
    Object.is
  );
  if (region) {
    return <RegionStagingBar region={region} />;
  }
  return soundtracked?.soundtrack ? (
    <SoundtrackStagingBar clip={soundtracked} segment={soundtracked.soundtrack} />
  ) : null;
};

type Segment = Region['segments'][number];
type Candidate = Segment['candidates'][number];

/** Said in a staging bar while the Video panel holds media its runs from the timeline leave out. */
const PanelMediaNote = () => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  return panelMediaIgnored(port.videoValues) ? (
    <Text color="fg.muted" flex="none" fontSize="sm">
      {t('widgets.timeline.region.panelMediaIgnored')}
    </Text>
  ) : null;
};

const SoundtrackStagingBar = ({ clip, segment }: { clip: Clip; segment: Segment }) => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const soundtrack = useSoundtrackGenerate();
  const doc = useTimeline((state) => state.document, Object.is);
  const unavailableReason = soundtrack.blocker(doc, clip) ?? undefined;
  const run = useCallback(() => void soundtrack.run(clip.id), [clip.id, soundtrack]);
  const regenerate = useCallback(() => soundtrack.run(clip.id), [clip.id, soundtrack]);

  return (
    <HStack
      aria-label={t('widgets.timeline.region.staging', { name: clip.source.videoName })}
      borderTopWidth="1px"
      borderColor="border.subtle"
      flex="none"
      gap="4"
      overflowX="auto"
      px="2"
      py="1"
      role="group"
    >
      <Button colorPalette="brand" size="xs" unavailableReason={unavailableReason} variant="solid" onClick={run}>
        <SparklesIcon />
        {t('widgets.timeline.region.generate', { count: port.videoValues?.batchCount ?? 1 })}
      </Button>
      <SegmentStaging
        label={t('widgets.timeline.clipMenu.generateSoundtrack')}
        regenerate={unavailableReason === undefined ? regenerate : null}
        regionId={clip.id}
        segment={segment}
      />
      <PanelMediaNote />
    </HStack>
  );
};

const RegionStagingBar = ({ region }: { region: Region }) => {
  const { t } = useTranslation();
  const generate = useRegionGenerate(region.id);
  const run = useCallback(() => void generate.run(), [generate]);
  const { claimInvoke, videoValues } = useSequenceGeneration();
  const ignored = panelMediaIgnored(videoValues);
  const { label, unavailableReason } = generate;
  // The latest run, so the claim is re-published only when what Invoke says changes.
  const runClaimed = useEffectEvent((prepend: boolean) => generate.run(undefined, prepend));
  // While this region is selected, the main Invoke runs its Generate.
  useEffect(() => {
    const description = t('widgets.timeline.region.invokeTarget', { label });
    return claimInvoke({
      description: ignored ? `${description} ${t('widgets.timeline.region.panelMediaIgnored')}` : description,
      run: (prepend) => runClaimed(prepend),
      unavailableReason,
    });
  }, [claimInvoke, ignored, label, t, unavailableReason]);

  return (
    <HStack
      aria-label={t('widgets.timeline.region.staging', {
        name: region.prompt.trim() || t('widgets.timeline.region.label'),
      })}
      borderTopWidth="1px"
      borderColor="border.subtle"
      flex="none"
      gap="4"
      overflowX="auto"
      px="2"
      py="1"
      role="group"
    >
      <Button
        colorPalette="brand"
        size="xs"
        unavailableReason={generate.unavailableReason}
        // Solid like the Invoke button: brand text alone is too faint on the light theme.
        variant="solid"
        onClick={run}
      >
        <SparklesIcon />
        {generate.label}
      </Button>
      {region.segments.map((segment, index) => (
        <SegmentStaging
          key={segment.id}
          label={region.segments.length > 1 ? t('widgets.timeline.region.segment', { index: index + 1 }) : null}
          regenerate={generate.unavailableReason === undefined ? generate.run : null}
          regionId={region.id}
          segment={segment}
        />
      ))}
      <PanelMediaNote />
    </HStack>
  );
};

const SegmentStaging = ({
  label,
  regenerate,
  regionId,
  segment,
}: {
  label: string | null;
  /** Generates this segment again; null while the region cannot generate. */
  regenerate: ((segmentId: string) => Promise<void>) | null;
  regionId: string;
  segment: Region['segments'][number];
}) => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const [chosenId, setChosenId] = useState<string | null>(null);
  const { candidates } = segment;
  const inFlight = useMemo(
    () => port.pending.filter((item) => item.segmentId === segment.id).map((item) => item.queueItemId),
    [port.pending, segment.id]
  );
  const shown =
    candidates.find((candidate) => candidate.id === chosenId) ??
    candidates.find((candidate) => candidate.id === segment.acceptedCandidateId) ??
    candidates.at(-1);
  const shownIndex = shown ? candidates.indexOf(shown) : -1;

  const step = useCallback(
    (by: number) => setChosenId(candidates[(shownIndex + by + candidates.length) % candidates.length]?.id ?? null),
    [candidates, shownIndex]
  );
  const previous = useCallback(() => step(-1), [step]);
  const next = useCallback(() => step(1), [step]);
  const once = useOneAtATime();
  const accept = useCallback(
    (shown: Candidate | undefined, stopRuns: boolean) =>
      once(async () => {
        if (!shown?.videoName || shown.id === segment.acceptedCandidateId) {
          return;
        }
        const video = await galleryItems.resolve({ kind: 'video', name: shown.videoName }).catch(() => null);
        if (video?.kind !== 'video') {
          toaster.create({ title: t('widgets.timeline.region.takeMissing'), type: 'error' });
          return;
        }
        const ticks = Math.round(video.durationSeconds * TICKS_PER_SECOND);
        store.rememberMedia(shown.videoName, ticks);
        // As when a video is placed: sound the gallery has not ruled out is kept.
        const sound = video.hasAudio === false ? null : ticks;
        if (
          !edit((doc) => acceptCandidate(doc, regionId, segment.id, shown.id, sound)) &&
          stopRuns &&
          inFlight.length > 0
        ) {
          // The take is chosen; what is still generating for this segment is no longer wanted.
          port.cancel(inFlight, true);
        }
      }),
    [edit, inFlight, once, port, regionId, segment.acceptedCandidateId, segment.id, store, t]
  );
  const runAccept = useCallback(() => void accept(shown, true), [accept, shown]);
  // A double-click on a take accepts that take, but leaves runs going: undo cannot bring a stopped run back.
  const acceptById = useCallback(
    (id: string) =>
      void accept(
        candidates.find((candidate) => candidate.id === id),
        false
      ),
    [accept, candidates]
  );
  const discard = useCallback(
    () => shown && edit((doc) => discardCandidates(doc, regionId, segment.id, [shown.id])),
    [edit, regionId, segment.id, shown]
  );
  const discardAll = useCallback(
    () =>
      edit((doc) =>
        discardCandidates(
          doc,
          regionId,
          segment.id,
          candidates.map((candidate) => candidate.id)
        )
      ),
    [candidates, edit, regionId, segment.id]
  );
  const stop = useCallback(() => port.cancel(inFlight), [inFlight, port]);
  const runRegenerate = useCallback(() => void regenerate?.(segment.id), [regenerate, segment.id]);

  return (
    <HStack flex="none" gap="1.5">
      {label ? (
        <Text color="fg.muted" fontSize="sm">
          {label}
        </Text>
      ) : null}
      {segment.outOfDate && segment.acceptedCandidateId !== null ? (
        <>
          <Badge colorPalette="orange" variant="solid">
            {t('widgets.timeline.region.outOfDate')}
          </Badge>
          <Button disabled={regenerate === null} size="xs" variant="outline" onClick={runRegenerate}>
            <RefreshCwIcon />
            {t('widgets.timeline.region.regenerate')}
          </Button>
        </>
      ) : null}
      {candidates.length === 0 && inFlight.length === 0 ? (
        <Text color="fg.subtle" fontSize="sm">
          {t('widgets.timeline.region.noCandidates')}
        </Text>
      ) : null}
      {candidates.length > 1 ? (
        <IconButton
          aria-label={t('widgets.timeline.region.previous')}
          size="xs"
          tooltip={t('widgets.timeline.region.previous')}
          variant="ghost"
          onClick={previous}
        >
          <ChevronLeftIcon />
        </IconButton>
      ) : null}
      {candidates.map((candidate, index) => (
        <CandidateThumb
          key={candidate.id}
          accepted={candidate.id === segment.acceptedCandidateId}
          id={candidate.id}
          label={t('widgets.timeline.region.candidate', { index: index + 1, seed: candidate.seed })}
          selected={candidate.id === shown?.id}
          videoName={candidate.videoName}
          onAccept={acceptById}
          onSelect={setChosenId}
        />
      ))}
      {candidates.length > 1 ? (
        <IconButton
          aria-label={t('widgets.timeline.region.next')}
          size="xs"
          tooltip={t('widgets.timeline.region.next')}
          variant="ghost"
          onClick={next}
        >
          <ChevronRightIcon />
        </IconButton>
      ) : null}
      {shown ? (
        <>
          <Button
            disabled={shown.id === segment.acceptedCandidateId || !shown.videoName}
            size="xs"
            variant="solid"
            onClick={runAccept}
          >
            {t('widgets.timeline.region.accept')}
          </Button>
          <Button size="xs" variant="ghost" onClick={discard}>
            {t('widgets.timeline.region.discard')}
          </Button>
          <Button size="xs" variant="ghost" onClick={discardAll}>
            {t('widgets.timeline.region.discardAll')}
          </Button>
        </>
      ) : null}
      {inFlight.length > 0 ? (
        <>
          <Spinner aria-hidden boxSize="3" />
          <RunStatus runs={inFlight} />
          <Button size="xs" variant="ghost" onClick={stop}>
            {t('widgets.timeline.region.stop')}
          </Button>
        </>
      ) : null}
    </HStack>
  );
};

/** The queue's own message for a run, cut to fit; whole in its title. */
const RunStatus = ({ runs }: { runs: readonly string[] }) => {
  const { t } = useTranslation();
  const progress = useRunProgress(useShownRun(runs));
  const label = progress?.waiting
    ? t('widgets.timeline.region.waiting')
    : (progress?.message ?? t('widgets.timeline.region.generating'));
  return (
    <Text color="fg.muted" fontSize="sm" maxW="20rem" minW="0" title={label} truncate>
      {label}
    </Text>
  );
};

const CandidateThumb = ({
  accepted,
  id,
  label,
  onAccept,
  onSelect,
  selected,
  videoName,
}: {
  accepted: boolean;
  id: string;
  label: string;
  onAccept: (id: string) => void;
  onSelect: (id: string) => void;
  selected: boolean;
  videoName: string | null;
}) => {
  const select = useCallback(() => onSelect(id), [id, onSelect]);
  const accept = useCallback(() => onAccept(id), [id, onAccept]);
  return (
    <Button
      aria-label={label}
      aria-pressed={selected}
      borderColor={selected ? 'accent.solid' : 'transparent'}
      borderWidth="2px"
      h="9"
      minW="16"
      p="0"
      position="relative"
      size="xs"
      variant="ghost"
      onClick={select}
      onDoubleClick={accept}
    >
      {videoName ? (
        <Image alt="" fit="cover" h="full" rounded="xs" src={galleryVideoUrls.thumbnail(videoName)} w="16" />
      ) : null}
      {accepted ? (
        <Icon
          as={CheckIcon}
          bg="green.solid"
          boxSize="3"
          color="white"
          position="absolute"
          right="0"
          rounded="full"
          top="0"
        />
      ) : null}
    </Button>
  );
};
