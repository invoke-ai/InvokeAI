import type { BlendingType, Transition } from '@features/sequence/core/document';
import type { KeyboardEvent, MouseEvent, PointerEvent } from 'react';

import { Box, Menu, Portal, Text } from '@chakra-ui/react';
import { BLENDING_TYPES, clipEnd } from '@features/sequence/core/document';
import { removeTransition, setTransitionType } from '@features/sequence/core/edits';
import { formatTimecode, ticksToPx } from '@features/sequence/core/timelineScale';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { MenuActionItem, MenuContent, useContextMenu } from '@platform/ui/Menu';
import { CheckIcon, SparklesIcon, Trash2Icon } from 'lucide-react';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { useGenerateTransition } from './regionActions';
import { useRegionRemovingEdit } from './regionGeneration';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TIMELINE_ITEM_ATTRIBUTE, TIMELINE_ORIGIN_ATTRIBUTE } from './timelineDnd';

const CHIP_CSS = {
  // A diagonal across the chip marks the blend.
  background:
    'linear-gradient(to top right, transparent calc(50% - 1px), {colors.fg.muted} 50%, transparent calc(50% + 1px)), {colors.bg.emphasized}',
  '&[data-selected]': { outline: '2px solid {colors.accent.solid}', outlineOffset: '1px' },
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '2px' },
} as const;

type ShownType = BlendingType | 'generate';

/** A blending transition drawn over the overlap of its two clips, above both; a generated one over its bridge. */
export const TimelineTransition = ({
  layer,
  transition,
}: {
  layer: number;
  transition: Transition & { type: ShownType };
}) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const start = useTimeline((state) => {
    const { clips } = state.document;
    if (transition.type === 'generate') {
      const from = clips.find((clip) => clip.id === transition.fromClipId);
      return from ? clipEnd(from) : 0;
    }
    return clips.find((clip) => clip.id === transition.toClipId)?.start ?? 0;
  });
  const names = useTimeline((state) =>
    [transition.fromClipId, transition.toClipId].map(
      (id) => state.document.clips.find((clip) => clip.id === id)?.source.videoName ?? ''
    )
  );
  const isSelected = useTimeline((state) => state.selectedId === transition.id);
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  const style = useMemo(
    () => ({ left: ticksToPx(start, pps), width: Math.max(4, ticksToPx(transition.duration, pps) - 1), zIndex: layer }),
    [layer, pps, start, transition.duration]
  );

  const select = useCallback(() => store.select(transition.id), [store, transition.id]);
  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      event.stopPropagation();
      if (event.button === 0) {
        select();
      }
    },
    [select]
  );
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        select();
      }
    },
    [select]
  );
  const openMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      event.preventDefault();
      select();
      const target = event.currentTarget;
      // Once removed, the chip leaves the page; focus goes to the playhead, which selects nothing, not the body.
      const restoreFocus = () =>
        (store.getSnapshot().document.transitions.some((other) => other.id === transition.id)
          ? target
          : target.closest('[role="region"]')?.querySelector<HTMLElement>(`[${TIMELINE_ORIGIN_ATTRIBUTE}]`)
        )?.focus();
      menu.open({ ...getContextMenuPoint(event), restoreFocus });
    },
    [menu, select, store, transition.id]
  );

  return (
    <>
      <Box
        aria-label={t('widgets.timeline.transitionLabel', {
          end: formatTimecode(start + transition.duration, fps),
          from: names[0],
          start: formatTimecode(start, fps),
          to: names[1],
          type: t(`widgets.timeline.transitionTypes.${transition.type}`),
        })}
        aria-pressed={isSelected}
        borderColor="border.emphasized"
        borderWidth="1px"
        css={CHIP_CSS}
        cursor="default"
        data-selected={isSelected || undefined}
        data-transition-id={transition.id}
        h="4"
        overflow="hidden"
        position="absolute"
        px="1"
        role="button"
        {...{ [TIMELINE_ITEM_ATTRIBUTE]: '' }}
        rounded="sm"
        style={style}
        tabIndex={0}
        top="50%"
        transform="translateY(-50%)"
        userSelect="none"
        onContextMenu={openMenu}
        onFocus={select}
        onKeyDown={handleKeyDown}
        onPointerDown={handlePointerDown}
      >
        <Text color="fg" fontSize="xs" lineHeight="14px" textAlign="center" truncate>
          {t(`widgets.timeline.transitionShort.${transition.type}`)}
        </Text>
      </Box>
      {shownAnchor ? (
        <TransitionMenu
          anchor={shownAnchor}
          isOpen={menu.anchor !== null}
          transition={transition}
          onClose={menu.close}
          onExitComplete={releaseMenu}
        />
      ) : null}
    </>
  );
};

const TransitionMenu = ({
  anchor,
  isOpen,
  onClose,
  onExitComplete,
  transition,
}: {
  anchor: { x: number; y: number };
  isOpen: boolean;
  onClose: () => void;
  onExitComplete: () => void;
  transition: Transition & { type: ShownType };
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const { blocker, run: generate } = useGenerateTransition();
  const doc = useTimeline((state) => state.document, Object.is);
  // A dry run of the edit: only when the document changes, not on every timeline update while the menu is open.
  const generateBlocker = useMemo(
    () => (transition.type === 'generate' ? null : blocker(doc, { transitionId: transition.id })),
    [blocker, doc, transition.id, transition.type]
  );
  const runGenerate = useCallback(() => void generate({ transitionId: transition.id }), [generate, transition.id]);
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => ({ height: 1, width: 1, x: anchor.x, y: anchor.y }),
      placement: 'bottom-start' as const,
    }),
    [anchor]
  );
  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        onClose();
      }
    },
    [onClose]
  );
  const remove = useCallback(() => edit((doc) => removeTransition(doc, transition.id)), [edit, transition.id]);
  // Leaving a generated transition removes its bridge; its runs still queued stop quietly, as on Delete region.
  const removingEdit = useRegionRemovingEdit();
  const pickType = useCallback(
    ({ value }: { value: string }) => {
      const type = BLENDING_TYPES.find((candidate) => candidate === value);
      if (type) {
        removingEdit((doc) => setTransitionType(doc, transition.id, type));
      }
    },
    [removingEdit, transition.id]
  );

  return (
    <Menu.Root
      lazyMount
      open={isOpen}
      positioning={positioning}
      unmountOnExit
      onExitComplete={onExitComplete}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="12rem">
            <Menu.RadioItemGroup value={transition.type} onValueChange={pickType}>
              {BLENDING_TYPES.map((type) => (
                <Menu.RadioItem key={type} value={type}>
                  <Menu.ItemIndicator />
                  <Menu.ItemText>{t(`widgets.timeline.transitionTypes.${type}`)}</Menu.ItemText>
                </Menu.RadioItem>
              ))}
            </Menu.RadioItemGroup>
            <MenuActionItem
              icon={transition.type === 'generate' ? CheckIcon : SparklesIcon}
              label={t('widgets.timeline.transitionTypes.generate')}
              unavailableReason={generateBlocker ?? undefined}
              value="type:generate"
              onSelect={transition.type === 'generate' ? noop : runGenerate}
            />
            {/* shortcut: duration is always the default; a duration field belongs here once users need to set it. */}
            <Menu.Separator />
            <MenuActionItem
              icon={Trash2Icon}
              label={t('widgets.timeline.transitionMenu.remove')}
              tone="danger"
              value="remove"
              onSelect={remove}
            />
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const noop = () => {};
