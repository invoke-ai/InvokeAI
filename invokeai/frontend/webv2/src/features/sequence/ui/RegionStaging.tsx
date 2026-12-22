import type { Clip, Region } from '@features/sequence/core/document';
import type { ReactNode } from 'react';

import { Badge, HStack, Icon, Image, Spinner, Text } from '@chakra-ui/react';
import { galleryVideoUrls } from '@features/gallery/utility';
import { acceptCandidate, discardCandidates } from '@features/sequence/core/edits';
import { highlightedTake } from '@features/sequence/core/regions';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { CheckIcon, ChevronLeftIcon, ChevronRightIcon, PlayIcon, RefreshCwIcon, SparklesIcon } from 'lucide-react';
import { useCallback, useEffectEvent, useId, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import {
  mediaLeftOut,
  regionValues,
  useOneAtATime,
  usePlayTake,
  useNewRegionInvoke,
  useRegionGenerate,
  useRegionPanelBinding,
  useSoundtrackGenerate,
  useTakeLookup,
} from './regionGeneration';
import { useRunProgress, useSequenceGeneration, useSequenceRuns, useShownRun } from './SequenceProjectContext';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

/** One height whatever it holds, with room for a horizontal scrollbar: the lanes above never move. */
const StagingStrip = ({ children, name }: { children: ReactNode; name?: string }) => {
  const { t } = useTranslation();
  return (
    <HStack
      aria-label={name && t('widgets.timeline.region.staging', { name })}
      borderTopWidth="1px"
      borderColor="border.subtle"
      flex="none"
      gap="4"
      h="14"
      overflowX="auto"
      overflowY="hidden"
      px="2"
      role={name ? 'group' : undefined}
    >
      {children}
    </HStack>
  );
};

/**
 * The selected region's Generate and, per segment, its candidates to step through, accept or discard; for a selected
 * video clip with a soundtrack, the same for its soundtrack. With neither selected it keeps its place, so that
 * selecting one does not put a button under the second click of a double-click.
 */
export const RegionStaging = () => {
  const { t } = useTranslation();
  useRegionPanelBinding();
  const hasTakes = useTimeline(
    ({ document }) => document.regions.length > 0 || document.clips.some((clip) => clip.soundtrack)
  );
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
  return (
    <>
      <NewRegionInvokeClaim />
      {soundtracked?.soundtrack ? (
        <SoundtrackStagingBar clip={soundtracked} segment={soundtracked.soundtrack} />
      ) : hasTakes ? (
        <StagingStrip>
          <Text color="fg.muted" flex="none" fontSize="sm">
            {t('widgets.timeline.region.selectHint')}
          </Text>
        </StagingStrip>
      ) : null}
    </>
  );
};

interface InvokeClaimProps {
  description: string;
  /** Read as Invoke is pressed, so a new one does not publish the claim again. */
  run: (prepend: boolean) => Promise<void>;
  unavailableReason: string | undefined;
}

/** Takes the Video editor's Invoke while mounted. What Invoke says is its identity: other words are another claim. */
const InvokeClaim = (props: InvokeClaimProps) => (
  <PublishedInvokeClaim key={JSON.stringify([props.description, props.unavailableReason])} {...props} />
);

const PublishedInvokeClaim = ({ description, run, unavailableReason }: InvokeClaimProps) => {
  const { claimInvoke } = useSequenceGeneration();
  const runLatest = useEffectEvent(run);
  // eslint-disable-next-line react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper
  useMountEffect(() => claimInvoke({ description, run: (prepend) => runLatest(prepend), unavailableReason }));
  return null;
};

const refuse = () => Promise.resolve();

/** A timeline that cannot show its sequence still takes the Video editor's Invoke, to say why it cannot run. */
export const RefusedInvokeClaim = ({ reason }: { reason: string }) => (
  <InvokeClaim description={reason} run={refuse} unavailableReason={reason} />
);

/** `key`'s notice naming the media a run leaves out, or null when it leaves out none. */
const useLeftOutText = (
  key: 'newRegionMediaLeftOut' | 'panelMediaLeftOut' | 'regionMediaLeftOut',
  items: ReturnType<typeof mediaLeftOut>
) => {
  const { i18n, t } = useTranslation();
  const named = items.map((item) => t(`widgets.timeline.region.media.${item}`));
  return named.length > 0
    ? t(`widgets.timeline.region.${key}`, {
        items: new Intl.ListFormat(i18n.language, { type: 'conjunction' }).format(named),
      })
    : null;
};

/** With no region selected, the main Invoke into the Video editor adds one at the playhead and generates into it. */
const NewRegionInvokeClaim = () => {
  const { t } = useTranslation();
  const { run, unavailableReason } = useNewRegionInvoke();
  const { videoValues } = useSequenceGeneration();
  // The panel's first and last frames become the region's keyframes, and the references its model takes stay with it.
  const ignored = useLeftOutText(
    'newRegionMediaLeftOut',
    mediaLeftOut(videoValues, { frames: true, references: true })
  );
  const description = t('widgets.timeline.region.invokeNewTarget');
  return (
    <InvokeClaim
      description={ignored ? `${description} ${ignored}` : description}
      run={run}
      unavailableReason={unavailableReason}
    />
  );
};

type Segment = Region['segments'][number];

/** Said in a staging bar while the Video panel holds media its runs from the timeline leave out. */
const PanelMediaNote = ({ text }: { text: string | null }) =>
  text ? (
    <Text color="fg.muted" flex="none" fontSize="sm">
      {text}
    </Text>
  ) : null;

const SoundtrackStagingBar = ({ clip, segment }: { clip: Clip; segment: Segment }) => {
  const { t } = useTranslation();
  const port = useSequenceGeneration();
  const soundtrack = useSoundtrackGenerate();
  const doc = useTimeline((state) => state.document, Object.is);
  const unavailableReason = soundtrack.blocker(doc, clip) ?? undefined;
  const run = useCallback(() => void soundtrack.run(clip.id), [clip.id, soundtrack]);
  const regenerate = useCallback(() => soundtrack.run(clip.id), [clip.id, soundtrack]);
  const leftOut = useLeftOutText('panelMediaLeftOut', mediaLeftOut(port.videoValues));

  return (
    <StagingStrip name={clip.source.videoName}>
      <Button colorPalette="brand" size="xs" unavailableReason={unavailableReason} variant="solid" onClick={run}>
        <SparklesIcon />
        {t('widgets.timeline.region.generateSound', { count: port.videoValues?.batchCount ?? 1 })}
      </Button>
      <SegmentStaging
        label={t('widgets.timeline.clipMenu.generateSoundtrack')}
        regenerate={unavailableReason === undefined ? regenerate : null}
        regionId={clip.id}
        segment={segment}
      />
      <PanelMediaNote text={leftOut} />
    </StagingStrip>
  );
};

const RegionStagingBar = ({ region }: { region: Region }) => {
  const { t } = useTranslation();
  const generate = useRegionGenerate(region.id);
  const run = useCallback(() => void generate.run(), [generate]);
  const port = useSequenceGeneration();
  const doc = useTimeline((state) => state.document, Object.is);
  const values = regionValues(port, doc, region);
  // The region's first and last frames are its keyframes, which its runs take.
  const ignored = useLeftOutText('regionMediaLeftOut', mediaLeftOut(values, { frames: true, references: true }));
  const invokeTarget = t('widgets.timeline.region.invokeTarget', { label: generate.label });
  const invoke = useCallback((prepend: boolean) => generate.run(undefined, prepend), [generate]);

  return (
    <StagingStrip name={region.prompt.trim() || t('widgets.timeline.region.label')}>
      {/* While this region is selected, the main Invoke runs its Generate. */}
      <InvokeClaim
        description={ignored ? `${invokeTarget} ${ignored}` : invokeTarget}
        run={invoke}
        unavailableReason={generate.unavailableReason}
      />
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
      <PanelMediaNote text={ignored} />
    </StagingStrip>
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
  const port = useSequenceRuns();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const chosenId = useTimeline((state) => state.chosenTakes[segment.id]);
  const { candidates } = segment;
  const inFlight = useMemo(
    () => port.pending.filter((item) => item.segmentId === segment.id).map((item) => item.queueItemId),
    [port.pending, segment.id]
  );
  const shown = highlightedTake(segment, chosenId);
  const shownIndex = shown ? candidates.indexOf(shown) : -1;

  const choose = useCallback((id: string) => store.chooseTake(segment.id, id), [segment.id, store]);
  const step = useCallback(
    (by: number) => choose(candidates[(shownIndex + by + candidates.length) % candidates.length]!.id),
    [candidates, choose, shownIndex]
  );
  const previous = useCallback(() => step(-1), [step]);
  const next = useCallback(() => step(1), [step]);
  const once = useOneAtATime();
  const lookUp = useTakeLookup();
  const accept = useCallback(
    () =>
      void once(async () => {
        if (!shown?.videoName || shown.id === segment.acceptedCandidateId) {
          return;
        }
        const media = await lookUp(shown.videoName);
        if (!media) {
          return;
        }
        const sound = media.hasSound ? media.ticks : null;
        if (!edit((doc) => acceptCandidate(doc, regionId, segment.id, shown.id, sound)) && inFlight.length > 0) {
          // The take is chosen; what is still generating for this segment is no longer wanted.
          port.cancel(inFlight, true);
        }
      }),
    [edit, inFlight, lookUp, once, port, regionId, segment.acceptedCandidateId, segment.id, shown]
  );
  const playTake = usePlayTake();
  const playById = useCallback((id?: string) => void playTake(regionId, segment, id), [playTake, regionId, segment]);
  const playShown = useCallback(() => playById(), [playById]);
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
          onPlay={playById}
          onSelect={choose}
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
          <Button disabled={!shown.videoName} size="xs" variant="outline" onClick={playShown}>
            <PlayIcon />
            {t('widgets.timeline.region.playTake')}
          </Button>
          <AcceptButton
            disabled={shown.id === segment.acceptedCandidateId || !shown.videoName}
            stops={inFlight.length}
            onClick={accept}
          />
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

/** Accept; while it can accept and takes of the segment are still generating, it says it stops them. */
const AcceptButton = ({ disabled, onClick, stops }: { disabled: boolean; onClick: () => void; stops: number }) => {
  const { t } = useTranslation();
  const descriptionId = useId();
  const warning = stops > 0 && !disabled ? t('widgets.timeline.region.acceptStops', { count: stops }) : null;
  const button = (
    <Button
      aria-describedby={warning ? descriptionId : undefined}
      disabled={disabled}
      size="xs"
      variant="solid"
      onClick={onClick}
    >
      {t('widgets.timeline.region.accept')}
    </Button>
  );
  return warning ? (
    <>
      <Tooltip content={warning}>{button}</Tooltip>
      <span hidden id={descriptionId}>
        {warning}
      </span>
    </>
  ) : (
    button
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
  onPlay,
  onSelect,
  selected,
  videoName,
}: {
  accepted: boolean;
  id: string;
  label: string;
  onPlay: (id: string) => void;
  onSelect: (id: string) => void;
  selected: boolean;
  videoName: string | null;
}) => {
  const { t } = useTranslation();
  const select = useCallback(() => onSelect(id), [id, onSelect]);
  const play = useCallback(() => onPlay(id), [id, onPlay]);
  return (
    <Tooltip content={t('widgets.timeline.region.playTakeHint')}>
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
        onDoubleClick={play}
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
    </Tooltip>
  );
};
