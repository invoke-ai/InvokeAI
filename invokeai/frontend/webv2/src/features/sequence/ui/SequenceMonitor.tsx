import type { LucideIcon } from 'lucide-react';

import { Box, chakra, Flex, HStack, Icon, Text } from '@chakra-ui/react';
import { allSegments, contentEnd } from '@features/sequence/core/document';
import { lastFrame } from '@features/sequence/core/monitor';
import { frameTicks } from '@features/sequence/core/timelineGesture';
import { formatTimecode } from '@features/sequence/core/timelineScale';
import { monitoredTake } from '@features/sequence/core/timelineStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { IconButton } from '@platform/ui/Button';
import { PauseIcon, PlayIcon, SkipBackIcon, SkipForwardIcon, StepBackIcon, StepForwardIcon } from 'lucide-react';
import { useCallback, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { MonitorPlayer, MonitorState } from './monitorPlayer';

import { useTimeline, useTimelineStore } from './TimelineContext';

// The frame sizes itself from the area's width and height (cqw/cqh) to fit it at the sequence's aspect ratio.
const SIZE_CONTAINER_CSS = { containerType: 'size' } as const;
const PICTURE_CSS = { inset: 0, position: 'absolute', visibility: 'hidden' } as const;

const selectPlaying = (state: MonitorState) => state.playing;
const selectNotice = (state: MonitorState) => state.notice;
const selectSoundBlocked = (state: MonitorState) => state.soundBlocked;

/** The picture at the playhead, letterboxed to the sequence format, with its transport. */
export const SequenceMonitor = ({ player }: { player: MonitorPlayer }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const width = useTimeline((state) => state.document.format?.width ?? 16, Object.is);
  const height = useTimeline((state) => state.document.format?.height ?? 9, Object.is);
  const isEmpty = useTimeline((state) => contentEnd(state.document) === 0, Object.is);
  const playing = useExternalStoreSelector(player.subscribe, player.getSnapshot, selectPlaying, Object.is);
  const notice = useExternalStoreSelector(player.subscribe, player.getSnapshot, selectNotice, Object.is);
  const soundBlocked = useExternalStoreSelector(player.subscribe, player.getSnapshot, selectSoundBlocked, Object.is);
  const previewed = useTimeline((state) => {
    const take = monitoredTake(state);
    const segment = take && allSegments(state.document).find((candidate) => candidate.id === take.segmentId);
    return segment
      ? {
          index: segment.candidates.findIndex((candidate) => candidate.id === take.candidateId) + 1,
          isAccepted: segment.acceptedCandidateId === take.candidateId,
        }
      : null;
  });
  const status = [
    previewed &&
      t(previewed.isAccepted ? 'widgets.timeline.monitor.previewing' : 'widgets.timeline.monitor.previewingStaged', {
        index: previewed.index,
      }),
    notice
      ? t('widgets.timeline.monitor.cantPlay', { name: notice })
      : soundBlocked && t('widgets.timeline.monitor.soundBlocked'),
  ].filter(Boolean);
  const frameStyle = useMemo(
    () => ({ aspectRatio: `${width} / ${height}`, width: `min(100cqw, calc(100cqh * ${width} / ${height}))` }),
    [height, width]
  );
  const pictureA = useRef<HTMLVideoElement>(null);
  const pictureB = useRef<HTMLVideoElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const sound = useRef<HTMLAudioElement>(null);
  useMountEffect(() =>
    player.attach({
      image: image.current!,
      pictures: [pictureA.current!, pictureB.current!],
      sound: sound.current!,
    })
  );

  // Written outside React: the playhead moves every frame while playing.
  const bindTimecode = useCallback(
    (element: HTMLElement | null) => {
      if (!element) {
        return;
      }
      const update = () => {
        const { document, playhead } = store.getSnapshot();
        const fps = document.format?.fps ?? null;
        const text = `${formatTimecode(playhead, fps)} / ${formatTimecode(contentEnd(document), fps)}`;
        if (element.textContent !== text) {
          element.textContent = text;
        }
      };
      update();
      return store.subscribe(update);
    },
    [store]
  );

  const step = useCallback(
    (frames: number) => {
      player.pause();
      const { document, playhead } = store.getSnapshot();
      const frame = frameTicks(document);
      store.setPlayhead((Math.round(playhead / frame) + frames) * frame);
    },
    [player, store]
  );
  const previousFrame = useCallback(() => step(-1), [step]);
  const nextFrame = useCallback(() => step(1), [step]);
  const goToStart = useCallback(() => store.setPlayhead(0), [store]);
  const goToEnd = useCallback(() => {
    store.setPlayhead(lastFrame(store.getSnapshot().document));
  }, [store]);

  return (
    <Flex bg="bg.inset" direction="column" h="full" minH="0">
      <Flex
        align="center"
        aria-label={t('widgets.timeline.monitor.label')}
        css={SIZE_CONTAINER_CSS}
        flex="1"
        justify="center"
        minH="0"
        p="2"
        role="group"
      >
        <Box bg="black" data-testid="timeline-monitor" overflow="hidden" position="relative" style={frameStyle}>
          <chakra.video
            ref={pictureA}
            css={PICTURE_CSS}
            data-monitor-picture=""
            h="full"
            objectFit="contain"
            w="full"
          />
          <chakra.video
            ref={pictureB}
            css={PICTURE_CSS}
            data-monitor-picture=""
            h="full"
            objectFit="contain"
            w="full"
          />
          <chakra.img
            ref={image}
            alt=""
            css={PICTURE_CSS}
            data-monitor-image=""
            h="full"
            objectFit="contain"
            w="full"
          />
          {/* Generated and edited media carries no caption tracks. */}
          {/* oxlint-disable-next-line jsx-a11y/media-has-caption */}
          <audio ref={sound} preload="auto" />
          {/* Always there: a status that appears already filled is not announced by several screen readers. */}
          <Text
            bg="blackAlpha.700"
            color="white"
            fontSize="sm"
            left="2"
            position="absolute"
            px={status.length > 0 ? '1.5' : '0'}
            py={status.length > 0 ? '0.5' : '0'}
            role="status"
            rounded="sm"
            top="2"
            whiteSpace="pre-line"
          >
            {status.join('\n')}
          </Text>
        </Box>
      </Flex>
      <HStack gap="1" justify="center" pb="1.5" px="2">
        <TransportButton
          disabled={isEmpty}
          icon={SkipBackIcon}
          label={t('widgets.timeline.monitor.start')}
          onClick={goToStart}
        />
        <TransportButton
          disabled={isEmpty}
          icon={StepBackIcon}
          label={t('widgets.timeline.monitor.previousFrame')}
          onClick={previousFrame}
        />
        <TransportButton
          disabled={isEmpty}
          icon={playing ? PauseIcon : PlayIcon}
          label={t(playing ? 'widgets.timeline.monitor.pause' : 'widgets.timeline.monitor.play')}
          onClick={player.toggle}
        />
        <TransportButton
          disabled={isEmpty}
          icon={StepForwardIcon}
          label={t('widgets.timeline.monitor.nextFrame')}
          onClick={nextFrame}
        />
        <TransportButton
          disabled={isEmpty}
          icon={SkipForwardIcon}
          label={t('widgets.timeline.monitor.end')}
          onClick={goToEnd}
        />
        <Text
          ref={bindTimecode}
          aria-label={t('widgets.timeline.monitor.timecode')}
          color="fg.muted"
          data-testid="timeline-monitor-timecode"
          fontSize="sm"
          fontVariantNumeric="tabular-nums"
          ms="2"
          role="timer"
        />
      </HStack>
    </Flex>
  );
};

const TransportButton = ({
  disabled,
  icon,
  label,
  onClick,
}: {
  disabled: boolean;
  icon: LucideIcon;
  label: string;
  onClick: () => void;
}) => (
  <IconButton aria-label={label} disabled={disabled} size="sm" tooltip={label} variant="ghost" onClick={onClick}>
    <Icon as={icon} boxSize="3.5" />
  </IconButton>
);
