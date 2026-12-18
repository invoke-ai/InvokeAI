import type { GalleryItem } from '@features/gallery';
import type { MouseEvent } from 'react';

import { Box, HStack, Icon, Menu, Portal, Separator, Text } from '@chakra-ui/react';
import { GalleryPickerPopover } from '@features/gallery/picker';
import {
  CLIP_FRAMES_MODES,
  type ClipFramesMode,
  clipEnd,
  type SequenceDocument,
  type Track,
} from '@features/sequence/core/document';
import { addTrack } from '@features/sequence/core/edits';
import { formatFps } from '@features/sequence/core/render';
import { fitPps, ppsToSlider, sliderToPps } from '@features/sequence/core/timelineScale';
import { Button, IconButton, ToggleIconButton } from '@platform/ui/Button';
import { IconRadioMenu, MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Slider } from '@platform/ui/Slider';
import {
  ChevronDownIcon,
  ChevronRightIcon,
  FilmIcon,
  FilePlus2Icon,
  GalleryHorizontalIcon,
  ImageIcon,
  ImageOffIcon,
  ImagesIcon,
  Link2Icon,
  MagnetIcon,
  MinusIcon,
  MousePointer2Icon,
  PanelRightIcon,
  PlusIcon,
  Redo2Icon,
  RepeatIcon,
  ClapperboardIcon,
  SparklesIcon,
  ScissorsIcon,
  TextCursorInputIcon,
  Undo2Icon,
} from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useNewRegion } from './regionActions';
import { RenderDialog } from './RenderDialog';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

export const TIMELINE_SCROLLER_ATTRIBUTE = 'data-timeline-scroller';
export const TRACK_HEADER_WIDTH = 192;

const ZOOM_STEP = 1.4;
const SLIDER_MAX = 1000;

const ACCEPT_VIDEO = ['video'] as const;

const CLIP_FRAMES_ICONS = {
  filmstrip: GalleryHorizontalIcon,
  head: ImageIcon,
  headTail: ImagesIcon,
  none: ImageOffIcon,
} as const satisfies Record<ClipFramesMode, unknown>;

/** The track of the selected clip or region, or of a selected transition's outgoing clip. */
const selectedTrackId = (doc: SequenceDocument, selectedId: string | null) => {
  const itemId = doc.transitions.find((transition) => transition.id === selectedId)?.fromClipId ?? selectedId;
  return [...doc.clips, ...doc.regions].find((item) => item.id === itemId)?.trackId;
};

const SUBMENU_POSITIONING = { placement: 'right-start' } as const;
const noop = () => undefined;

/** Where a track's last clip or region ends; 0 on an empty track. */
const trackEnd = (doc: SequenceDocument, trackId: string) =>
  Math.max(
    0,
    ...doc.clips.filter((clip) => clip.trackId === trackId).map(clipEnd),
    ...doc.regions.filter((region) => region.trackId === trackId).map((region) => region.start + region.duration)
  );

/** Adds a region right after the last element on `track`; `label` names it when it is the only video track. */
const RegionTrackItem = ({ label, track }: { label?: string; track: Track }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const newRegion = useNewRegion();
  const add = useCallback(
    () => newRegion(track.id, trackEnd(store.getSnapshot().document, track.id)),
    [newRegion, store, track.id]
  );
  return (
    <MenuActionItem
      icon={label ? SparklesIcon : undefined}
      label={label ?? track.name}
      unavailableReason={track.locked ? t('widgets.timeline.notices.locked', { track: track.name }) : undefined}
      value={track.id}
      onSelect={add}
    />
  );
};

/**
 * "Generation region": with one video track, adds to it; with more, a submenu of them, the selected item's first. The
 * region goes after the track's last element.
 */
const RegionTrackMenu = () => {
  const { t } = useTranslation();
  const tracks = useTimeline((state) => state.document.tracks);
  const selectedTrack = useTimeline((state) => selectedTrackId(state.document, state.selectedId));
  const videoTracks = tracks
    .filter((track) => track.kind === 'video')
    .sort((left, right) => Number(right.id === selectedTrack) - Number(left.id === selectedTrack));

  if (videoTracks.length <= 1) {
    return videoTracks[0] ? (
      <RegionTrackItem label={t('widgets.timeline.addRegion')} track={videoTracks[0]} />
    ) : (
      <MenuActionItem
        icon={SparklesIcon}
        label={t('widgets.timeline.addRegion')}
        unavailableReason={t('widgets.timeline.addRegionNoTrack')}
        value="region"
        onSelect={noop}
      />
    );
  }

  return (
    <Menu.Root positioning={SUBMENU_POSITIONING}>
      <Menu.TriggerItem>
        <HStack gap="2" minW="0" w="full">
          <Icon as={SparklesIcon} boxSize="3.5" color="fg.subtle" flexShrink={0} />
          <Text flex="1" fontSize="md">
            {t('widgets.timeline.addRegion')}
          </Text>
          <Icon as={ChevronRightIcon} boxSize="3" color="fg.subtle" flexShrink={0} />
        </HStack>
      </Menu.TriggerItem>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="10rem">
            {videoTracks.map((track) => (
              <RegionTrackItem key={track.id} track={track} />
            ))}
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

export const TimelineToolbar = ({ onAddVideo }: { onAddVideo: (item: GalleryItem) => void }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const format = useTimeline((state) => state.document.format);
  const tool = useTimeline((state) => state.tool);
  const snap = useTimeline((state) => state.snap);
  const clipFrames = useTimeline((state) => state.clipFrames);
  const clipFramesOptions = useMemo(
    () =>
      CLIP_FRAMES_MODES.map((value) => ({
        icon: CLIP_FRAMES_ICONS[value],
        label: t(`widgets.timeline.clipFrames.${value}`),
        value,
      })),
    [t]
  );
  const linkedSelection = useTimeline((state) => state.linkedSelection);
  const loop = useTimeline((state) => state.loop);
  const inspector = useTimeline((state) => state.inspector);
  const canUndo = useTimeline((state) => state.past.length > 0);
  const canRedo = useTimeline((state) => state.future.length > 0);
  const pps = useTimeline((state) => state.pps);
  const hasClips = useTimeline((state) => state.document.clips.length > 0);
  const [isRenderOpen, setRenderOpen] = useState(false);
  const [renderOpening, setRenderOpening] = useState(0);
  const openRender = useCallback(() => {
    setRenderOpening((count) => count + 1);
    setRenderOpen(true);
  }, []);
  const closeRender = useCallback(() => setRenderOpen(false), []);
  const sliderValue = useMemo(() => [Math.round(ppsToSlider(pps) * SLIDER_MAX)], [pps]);
  const sliderLabel = useMemo(() => [t('widgets.timeline.zoom')], [t]);

  // Below the selected item's track, else at the end; a new audio track goes at the end.
  const addVideoTrack = useCallback(
    () =>
      edit((doc) => {
        const trackId = selectedTrackId(doc, store.getSnapshot().selectedId);
        const index = doc.tracks.findIndex((track) => track.id === trackId);
        return addTrack(doc, 'video', undefined, index < 0 ? undefined : index + 1);
      }),
    [edit, store]
  );
  const [isPickerOpen, setPickerOpen] = useState(false);
  const openPicker = useCallback(() => setPickerOpen(true), []);
  const addAudioTrack = useCallback(() => edit((doc) => addTrack(doc, 'audio')), [edit]);
  const selectTool = useCallback(() => store.setTool('select'), [store]);
  const splitTool = useCallback(() => store.setTool('split'), [store]);
  const rangeTool = useCallback(() => store.setTool('range'), [store]);
  const zoomIn = useCallback(() => store.setPps(store.getSnapshot().pps * ZOOM_STEP), [store]);
  const zoomOut = useCallback(() => store.setPps(store.getSnapshot().pps / ZOOM_STEP), [store]);
  const handleSlide = useCallback(
    ({ value }: { value: number[] }) => store.setPps(sliderToPps((value[0] ?? 0) / SLIDER_MAX)),
    [store]
  );
  const fit = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      const scroller = event.currentTarget
        .closest('[role="region"]')
        ?.querySelector(`[${TIMELINE_SCROLLER_ATTRIBUTE}]`);
      const end = store.getSnapshot().document.clips.reduce((latest, clip) => Math.max(latest, clipEnd(clip)), 0);
      store.setPps(fitPps((scroller?.clientWidth ?? 0) - TRACK_HEADER_WIDTH - 16, end));
      scroller?.scrollTo({ left: 0 });
    },
    [store]
  );
  const formatPps = useCallback((value: number) => String(Math.round(sliderToPps(value / SLIDER_MAX))), []);

  return (
    <HStack
      aria-label={t('widgets.timeline.tools')}
      borderBottomWidth="1px"
      borderColor="border.subtle"
      flexWrap="wrap"
      gap="1"
      px="2"
      py="1.5"
      role="toolbar"
    >
      <HStack bg="bg.inset" color="fg.muted" gap="1.5" h="7" px="2" rounded="md">
        <Icon as={FilmIcon} boxSize="3" />
        <Text fontSize="sm" fontVariantNumeric="tabular-nums">
          {format ? `${format.width}×${format.height} · ${formatFps(format.fps)} fps` : t('widgets.timeline.noFormat')}
        </Text>
      </HStack>
      <Separator h="5" orientation="vertical" />
      <ToggleIconButton
        checked={tool === 'select'}
        icon={MousePointer2Icon}
        label={t('widgets.timeline.selectTool')}
        onCheckedChange={selectTool}
      />
      <ToggleIconButton
        checked={tool === 'split'}
        icon={ScissorsIcon}
        label={t('widgets.timeline.splitTool')}
        onCheckedChange={splitTool}
      />
      <ToggleIconButton
        checked={tool === 'range'}
        icon={TextCursorInputIcon}
        label={t('widgets.timeline.rangeTool')}
        tooltip={t('widgets.timeline.rangeToolHint')}
        onCheckedChange={rangeTool}
      />
      <Separator h="5" orientation="vertical" />
      <Menu.Root lazyMount unmountOnExit>
        <Menu.Trigger asChild>
          <Button size="xs" variant="ghost">
            <Icon as={PlusIcon} boxSize="3" />
            {t('widgets.timeline.addElement')}
            <Icon as={ChevronDownIcon} boxSize="3" />
          </Button>
        </Menu.Trigger>
        <Portal>
          <Menu.Positioner>
            <MenuContent minW="12rem">
              <MenuActionItem
                icon={FilePlus2Icon}
                label={t('widgets.timeline.importVideo')}
                value="importVideo"
                onSelect={openPicker}
              />
              <MenuActionItem
                icon={PlusIcon}
                label={t('widgets.timeline.addVideoTrack')}
                value="videoTrack"
                onSelect={addVideoTrack}
              />
              <MenuActionItem
                icon={PlusIcon}
                label={t('widgets.timeline.addAudioTrack')}
                value="audioTrack"
                onSelect={addAudioTrack}
              />
              <RegionTrackMenu />
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      {/* Opened from the menu: anchored beside it, with no trigger of its own to click. */}
      <GalleryPickerPopover
        accept={ACCEPT_VIDEO}
        label={t('widgets.timeline.importVideo')}
        open={isPickerOpen}
        onOpenChange={setPickerOpen}
        onPick={onAddVideo}
      >
        <Box aria-hidden h="7" ml="-1" tabIndex={-1} w="0" />
      </GalleryPickerPopover>
      <ToggleIconButton
        checked={snap}
        icon={MagnetIcon}
        label={t('widgets.timeline.snap')}
        onCheckedChange={store.setSnap}
      />
      <ToggleIconButton
        checked={linkedSelection}
        icon={Link2Icon}
        label={t('widgets.timeline.linkedSelection')}
        onCheckedChange={store.setLinkedSelection}
      />
      <IconRadioMenu
        label={t('widgets.timeline.clipFrames.label')}
        options={clipFramesOptions}
        tooltip={t('widgets.timeline.clipFrames.label')}
        triggerLabel={t('widgets.timeline.clipFrames.trigger', {
          mode: t(`widgets.timeline.clipFrames.${clipFrames}`),
        })}
        value={clipFrames}
        onValueChange={store.setClipFrames}
      />
      <ToggleIconButton
        checked={loop}
        icon={RepeatIcon}
        label={t('widgets.timeline.loop')}
        onCheckedChange={store.setLoop}
      />
      <ToggleIconButton
        checked={inspector}
        icon={PanelRightIcon}
        label={t('widgets.timeline.inspector.toggle')}
        onCheckedChange={store.setInspector}
      />
      <Separator h="5" orientation="vertical" />
      <IconButton
        aria-label={t('widgets.timeline.undo')}
        disabled={!canUndo}
        size="sm"
        tooltip={t('widgets.timeline.undo')}
        variant="ghost"
        onClick={store.undo}
      >
        <Icon as={Undo2Icon} boxSize="3.5" />
      </IconButton>
      <IconButton
        aria-label={t('widgets.timeline.redo')}
        disabled={!canRedo}
        size="sm"
        tooltip={t('widgets.timeline.redo')}
        variant="ghost"
        onClick={store.redo}
      >
        <Icon as={Redo2Icon} boxSize="3.5" />
      </IconButton>
      <HStack flex="1" />
      <Button size="xs" variant="ghost" onClick={fit}>
        {t('widgets.timeline.zoomFit')}
      </Button>
      <IconButton
        aria-label={t('widgets.timeline.zoomOut')}
        size="sm"
        tooltip={t('widgets.timeline.zoomOut')}
        variant="ghost"
        onClick={zoomOut}
      >
        <Icon as={MinusIcon} boxSize="3.5" />
      </IconButton>
      <Slider
        aria-label={sliderLabel}
        formatValue={formatPps}
        max={SLIDER_MAX}
        min={0}
        size="md"
        value={sliderValue}
        w="28"
        onValueChange={handleSlide}
      />
      <IconButton
        aria-label={t('widgets.timeline.zoomIn')}
        size="sm"
        tooltip={t('widgets.timeline.zoomIn')}
        variant="ghost"
        onClick={zoomIn}
      >
        <Icon as={PlusIcon} boxSize="3.5" />
      </IconButton>
      <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" minW="16" textAlign="end">
        {t('widgets.timeline.ppsReadout', { pps: Math.round(pps) })}
      </Text>
      <Separator h="5" orientation="vertical" />
      <Button
        size="xs"
        unavailableReason={hasClips ? undefined : t('widgets.timeline.render.noClips')}
        variant="outline"
        onClick={openRender}
      >
        <Icon as={ClapperboardIcon} boxSize="3" />
        {t('widgets.timeline.render.button')}
      </Button>
      <RenderDialog open={isRenderOpen} opening={renderOpening} onClose={closeRender} />
    </HStack>
  );
};
