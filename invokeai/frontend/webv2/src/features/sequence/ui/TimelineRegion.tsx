import type { Keyframe, Region } from '@features/sequence/core/document';
import type { FormEvent, KeyboardEvent, MouseEvent, PointerEvent } from 'react';

import { Badge, Box, chakra, HoverCard, HStack, Image, Menu, Portal, Stack, Text, Textarea } from '@chakra-ui/react';
import { galleryImageUrls, isSingleGalleryImageDragData, useGalleryItemDroppable } from '@features/gallery/utility';
import { moveRegion, removeKeyframe, removeRegion, resizeRegion, setRegionPrompt } from '@features/sequence/core/edits';
import { acceptedSegments } from '@features/sequence/core/regions';
import { DRAG_THRESHOLD_PX, frameTicks } from '@features/sequence/core/timelineGesture';
import { formatTimecode, pxToTicks, ticksToPx } from '@features/sequence/core/timelineScale';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Field } from '@platform/ui/Field';
import { MenuActionItem, useContextMenu } from '@platform/ui/Menu';
import { MessageSquareTextIcon, SparklesIcon, Trash2Icon, XIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { TimelineRegionDropData } from './timelineDnd';

import { AnchoredMenu } from './AnchoredMenu';
import { useRegionGenerate } from './regionGeneration';
import { useSequenceGeneration } from './SequenceProjectContext';
import { ClipFrame, FRAME_TILE_HEIGHT } from './TimelineClip';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

const HANDLE_PX = 6;
const KEYFRAME_THUMB = { height: 27, width: 48 };
/** Keyframes closer than this to a neighbour draw as diamonds, so thumbnails never overlap. */
const KEYFRAME_THUMB_MIN_GAP_PX = 78;
const KEYFRAME_PREVIEW_POSITIONING = { placement: 'top' } as const;

const REGION_CSS = {
  '&[data-selected]': { outline: '2px solid {colors.accent.solid}', outlineOffset: '1px' },
  '&[data-over]': { bg: 'accent.subtle' },
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '2px' },
  '& [data-handle]': {
    bg: 'fg',
    bottom: 0,
    opacity: 0.25,
    position: 'absolute',
    right: 0,
    top: 0,
    w: `${HANDLE_PX}px`,
  },
} as const;

type Drag = { edge: 'move' | 'end'; delta: number };

export const TimelineRegion = ({
  collapsed,
  locked,
  region,
  trackName,
}: {
  collapsed: boolean;
  locked: boolean;
  region: Region;
  trackName: string;
}) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const format = useTimeline((state) => state.document.format);
  const frame = useTimeline((state) => frameTicks(state.document));
  const isSelected = useTimeline((state) => state.selectedId === region.id);
  const pending = useSequenceGeneration().pending;
  const [drag, setDrag] = useState<Drag | null>(null);
  const gesture = useRef<{ edge: Drag['edge']; x0: number; y0: number; dragging: boolean } | null>(null);
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  const [promptOpen, setPromptOpen] = useState(false);
  const openPrompt = useCallback(() => setPromptOpen(true), []);
  const closePrompt = useCallback(() => setPromptOpen(false), []);
  const data = useMemo<TimelineRegionDropData>(() => ({ kind: 'timeline-region', regionId: region.id }), [region.id]);
  const { isOver, setNodeRef } = useGalleryItemDroppable(isSingleGalleryImageDragData, {
    data,
    id: `timeline-region:${region.id}`,
  });

  const start = region.start + (drag?.edge === 'move' ? drag.delta : 0);
  const duration = region.duration + (drag?.edge === 'end' ? drag.delta : 0);
  const width = Math.max(2, ticksToPx(duration, pps) - 1);
  const style = useMemo(() => ({ left: ticksToPx(start, pps), width }), [pps, start, width]);
  const name = region.prompt.trim() || t('widgets.timeline.region.label');
  const tilePx = Math.round(FRAME_TILE_HEIGHT * (format ? format.width / format.height : 16 / 9));

  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) {
        return;
      }
      event.stopPropagation();
      store.select(region.id);
      const rect = event.currentTarget.getBoundingClientRect();
      event.currentTarget.setPointerCapture(event.pointerId);
      const edge = rect.right - event.clientX < HANDLE_PX ? 'end' : 'move';
      gesture.current = { dragging: false, edge, x0: event.clientX, y0: event.clientY };
    },
    [region.id, store]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const current = gesture.current;
      const dx = event.clientX - (current?.x0 ?? 0);
      if (!current || (!current.dragging && Math.hypot(dx, event.clientY - current.y0) < DRAG_THRESHOLD_PX)) {
        return;
      }
      current.dragging = true;
      const delta = Math.round(pxToTicks(dx, store.getSnapshot().pps) / frame) * frame;
      setDrag({
        delta: current.edge === 'move' ? Math.max(-region.start, delta) : Math.max(frame - region.duration, delta),
        edge: current.edge,
      });
    },
    [frame, region.duration, region.start, store]
  );
  const endGesture = useCallback(() => {
    gesture.current = null;
    setDrag(null);
  }, []);
  const handlePointerUp = useCallback(() => {
    endGesture();
    if (!drag || drag.delta === 0) {
      return;
    }
    edit((doc) =>
      drag.edge === 'move'
        ? moveRegion(doc, region.id, region.start + drag.delta)
        : resizeRegion(doc, region.id, region.duration + drag.delta)
    );
  }, [drag, edit, endGesture, region.duration, region.id, region.start]);

  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget || event.metaKey || event.ctrlKey) {
        return;
      }
      const step = event.key === 'ArrowLeft' ? -frame : event.key === 'ArrowRight' ? frame : 0;
      if (event.key === 'Enter' || event.key === ' ') {
        store.select(region.id);
      } else if (step !== 0 && event.altKey && event.shiftKey) {
        // As for clips: Alt+Shift trims the end. A region's start is not trimmed; it moves.
        edit((doc) => resizeRegion(doc, region.id, region.duration + step));
      } else if (step !== 0 && !event.altKey) {
        edit((doc) => moveRegion(doc, region.id, Math.max(0, region.start + step)));
      } else {
        return;
      }
      event.preventDefault();
    },
    [edit, frame, region.duration, region.id, region.start, store]
  );
  const handleFocus = useCallback(() => store.select(region.id), [region.id, store]);
  const openMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      event.preventDefault();
      event.stopPropagation();
      store.select(region.id);
      const target = event.currentTarget;
      menu.open({ ...getContextMenuPoint(event), restoreFocus: () => target.focus() });
    },
    [menu, region.id, store]
  );

  const keyframes = region.keyframes.map((keyframe, index) => {
    const at = ticksToPx(keyframe.at, pps);
    const gaps = [region.keyframes[index - 1], region.keyframes[index + 1]].map((other) =>
      other ? Math.abs(ticksToPx(other.at, pps) - at) : Infinity
    );
    return { at, compact: Math.min(...gaps) < KEYFRAME_THUMB_MIN_GAP_PX, keyframe };
  });

  return (
    <>
      <Box
        ref={setNodeRef}
        aria-label={t('widgets.timeline.region.regionLabel', {
          end: formatTimecode(start + duration, fps),
          name,
          start: formatTimecode(start, fps),
          track: trackName,
        })}
        aria-pressed={isSelected}
        bg="purple.subtle"
        borderColor="purple.solid"
        borderStyle="dashed"
        borderWidth="1px"
        bottom={collapsed ? '0.5' : '1'}
        css={REGION_CSS}
        cursor={locked ? 'not-allowed' : 'grab'}
        data-over={isOver || undefined}
        data-region-id={region.id}
        data-selected={isSelected || undefined}
        position="absolute"
        px="2"
        role="button"
        rounded="sm"
        style={style}
        tabIndex={0}
        top={collapsed ? '0.5' : '1'}
        touchAction="none"
        userSelect="none"
        onContextMenu={openMenu}
        onFocus={handleFocus}
        onKeyDown={handleKeyDown}
        onLostPointerCapture={endGesture}
        onPointerCancel={endGesture}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        {collapsed
          ? null
          : acceptedSegments(region).map((segment) => (
              <ClipFrame
                key={segment.segmentId + segment.videoName}
                at={0}
                frame={frame}
                left={ticksToPx(segment.start - region.start, pps)}
                request={drag === null}
                tilePx={tilePx}
                videoName={segment.videoName}
              />
            ))}
        <HStack gap="1" maxW="full" minW="0" position="relative" w="fit-content">
          <Text bg="bg.panel/80" color="fg" fontSize={collapsed ? 'xs' : 'sm'} px="1" rounded="xs" truncate>
            {name}
          </Text>
          {region.segments.map((segment) => (
            <SegmentBadge
              key={segment.id}
              accepted={segment.acceptedCandidateId !== null}
              generating={pending.some((item) => item.segmentId === segment.id)}
              staged={segment.candidates.length}
            />
          ))}
        </HStack>
        {collapsed ? null : <Box cursor="ew-resize" data-handle="" />}
      </Box>
      {/* Beside the region, not in it: the region is a control, and a control holds no other. */}
      {collapsed
        ? null
        : keyframes.map(({ at, compact, keyframe }) => (
            <RegionKeyframe
              key={keyframe.id}
              atEnd={keyframe.at === region.duration && keyframe.at > 0}
              compact={compact}
              keyframe={keyframe}
              left={style.left + at}
              regionId={region.id}
            />
          ))}
      {shownAnchor ? (
        <RegionMenu
          anchor={shownAnchor}
          isOpen={menu.anchor !== null}
          region={region}
          onClose={menu.close}
          onEditPrompt={openPrompt}
          onExitComplete={releaseMenu}
        />
      ) : null}
      <PromptDialog open={promptOpen} region={region} onClose={closePrompt} />
    </>
  );
};

const SegmentBadge = ({ accepted, generating, staged }: { accepted: boolean; generating: boolean; staged: number }) => {
  const { t } = useTranslation();
  const label = generating
    ? t('widgets.timeline.region.generating')
    : accepted
      ? t('widgets.timeline.region.accepted')
      : staged > 0
        ? t('widgets.timeline.region.staged', { count: staged })
        : null;
  return label ? (
    <Badge colorPalette={accepted ? 'green' : 'purple'} data-segment-status="" variant="solid">
      {label}
    </Badge>
  ) : null;
};

const RegionKeyframe = ({
  atEnd,
  compact,
  keyframe,
  left,
  regionId,
}: {
  atEnd: boolean;
  compact: boolean;
  keyframe: Keyframe;
  left: number;
  regionId: string;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const url = galleryImageUrls.thumbnail(keyframe.image.imageName);
  const remove = useCallback(
    () => edit((doc) => removeKeyframe(doc, regionId, keyframe.id)),
    [edit, keyframe.id, regionId]
  );
  // The thumbnail hangs inside the region from its tick: right of a start keyframe, left of an end one.
  const style = useMemo(
    () => ({ left: left - (compact ? 5 : atEnd ? KEYFRAME_THUMB.width : 0) }),
    [atEnd, compact, left]
  );
  const stop = useCallback((event: PointerEvent) => event.stopPropagation(), []);

  return (
    <HoverCard.Root lazyMount openDelay={200} positioning={KEYFRAME_PREVIEW_POSITIONING} unmountOnExit>
      <HoverCard.Trigger asChild>
        <chakra.button
          aria-label={t('widgets.timeline.region.keyframeLabel', { time: formatTimecode(keyframe.at, fps) })}
          bottom="2"
          data-keyframe-id={keyframe.id}
          position="absolute"
          style={style}
          type="button"
          onPointerDown={stop}
        >
          {compact ? (
            <Box bg="purple.solid" boxSize="2.5" transform="rotate(45deg)" />
          ) : (
            <Image
              alt=""
              borderColor="purple.solid"
              borderWidth="1px"
              draggable={false}
              fit="cover"
              h={`${KEYFRAME_THUMB.height}px`}
              rounded="xs"
              src={url}
              w={`${KEYFRAME_THUMB.width}px`}
            />
          )}
        </chakra.button>
      </HoverCard.Trigger>
      <Portal>
        <HoverCard.Positioner>
          <HoverCard.Content p="2">
            <Stack gap="2">
              <Image alt="" fit="contain" h="135px" src={url} w="240px" />
              <Button size="xs" variant="outline" onClick={remove}>
                <XIcon />
                {t('widgets.timeline.region.removeKeyframe')}
              </Button>
            </Stack>
          </HoverCard.Content>
        </HoverCard.Positioner>
      </Portal>
    </HoverCard.Root>
  );
};

const RegionMenu = ({
  anchor,
  isOpen,
  onClose,
  onEditPrompt,
  onExitComplete,
  region,
}: {
  anchor: { x: number; y: number };
  isOpen: boolean;
  onClose: () => void;
  onEditPrompt: () => void;
  onExitComplete: () => void;
  region: Region;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const generate = useRegionGenerate(region.id);
  const run = useCallback(() => void generate.run(), [generate]);
  const remove = useCallback(() => edit((doc) => removeRegion(doc, region.id)), [edit, region.id]);
  const first = region.keyframes.find((keyframe) => keyframe.at === 0);
  const last = region.keyframes.find((keyframe) => keyframe.at === region.duration && keyframe.at > 0);

  return (
    <AnchoredMenu anchor={anchor} isOpen={isOpen} onClose={onClose} onExitComplete={onExitComplete}>
      <MenuActionItem
        icon={SparklesIcon}
        label={generate.label}
        unavailableReason={generate.unavailableReason}
        value="generate"
        onSelect={run}
      />
      <MenuActionItem
        icon={MessageSquareTextIcon}
        label={t('widgets.timeline.region.prompt')}
        value="prompt"
        onSelect={onEditPrompt}
      />
      {first ? <RemoveKeyframeItem keyframeId={first.id} labelKey="removeStartKeyframe" regionId={region.id} /> : null}
      {last ? <RemoveKeyframeItem keyframeId={last.id} labelKey="removeEndKeyframe" regionId={region.id} /> : null}
      <Menu.Separator />
      <MenuActionItem
        icon={Trash2Icon}
        label={t('widgets.timeline.region.delete')}
        tone="danger"
        value="delete"
        onSelect={remove}
      />
    </AnchoredMenu>
  );
};

const RemoveKeyframeItem = ({
  keyframeId,
  labelKey,
  regionId,
}: {
  keyframeId: string;
  labelKey: 'removeStartKeyframe' | 'removeEndKeyframe';
  regionId: string;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const remove = useCallback(
    () => edit((doc) => removeKeyframe(doc, regionId, keyframeId)),
    [edit, keyframeId, regionId]
  );
  return (
    <MenuActionItem icon={XIcon} label={t(`widgets.timeline.region.${labelKey}`)} value={labelKey} onSelect={remove} />
  );
};

const PromptDialog = ({ onClose, open, region }: { onClose: () => void; open: boolean; region: Region }) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const handleOpenChange = useCallback((event: { open: boolean }) => !event.open && onClose(), [onClose]);
  const save = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const prompt = new FormData(event.currentTarget).get('prompt')?.toString() ?? '';
      edit((doc) => setRegionPrompt(doc, region.id, prompt.trim()));
      onClose();
    },
    [edit, onClose, region.id]
  );

  return (
    <Dialog.Root lazyMount open={open} size="sm" unmountOnExit onOpenChange={handleOpenChange}>
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <chakra.form onSubmit={save}>
              <Dialog.Header>
                <Dialog.Title>{t('widgets.timeline.region.promptTitle')}</Dialog.Title>
              </Dialog.Header>
              <Dialog.Body>
                <Field
                  helpText={t('widgets.timeline.region.promptHint')}
                  label={t('widgets.timeline.region.promptTitle')}
                >
                  <Textarea defaultValue={region.prompt} name="prompt" rows={4} />
                </Field>
              </Dialog.Body>
              <Dialog.Footer>
                <Button type="button" variant="ghost" onClick={onClose}>
                  {t('common.cancel')}
                </Button>
                <Button type="submit" variant="solid">
                  {t('widgets.timeline.region.save')}
                </Button>
              </Dialog.Footer>
            </chakra.form>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
