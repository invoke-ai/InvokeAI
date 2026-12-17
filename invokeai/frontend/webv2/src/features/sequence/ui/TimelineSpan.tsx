import type { MouseEvent, PointerEvent } from 'react';

import { Box } from '@chakra-ui/react';
import { spanBetween, spanItem } from '@features/sequence/core/timelineGesture';
import { pxToTicks, ticksToPx } from '@features/sequence/core/timelineScale';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { MenuActionItem, useContextMenu } from '@platform/ui/Menu';
import { MessageSquareTextIcon, SparklesIcon } from 'lucide-react';
import { useCallback, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { AnchoredMenu } from './AnchoredMenu';
import { useRegenerateSpan } from './regionActions';
import { useTimeline, useTimelineStore } from './TimelineContext';

const SPAN_CSS = {
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '2px' },
} as const;

/** The timeline tick under the pointer, measured from the lane the span is drawn in. */
const tickAt = (event: PointerEvent<HTMLDivElement>, pps: number) =>
  pxToTicks(event.clientX - event.currentTarget.parentElement!.getBoundingClientRect().left, pps);

type SpanItem = NonNullable<ReturnType<typeof spanItem>>;

/**
 * The range tool's span, drawn in its clip's or region's lane over it (not inside it, as each is a control of its
 * own); its menu regenerates that stretch of picture, and a range drag on it picks a new span on the same item.
 */
export const TimelineSpan = ({ trackId }: { trackId: string }) => {
  const item = useTimeline((state) => {
    const found = state.span ? spanItem(state.document, state.span.itemId) : undefined;
    return found?.trackId === trackId ? found : undefined;
  });
  return item ? <SpanOverlay item={item} /> : null;
};

const SpanOverlay = ({ item }: { item: SpanItem }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const span = useTimeline((state) => state.span!, Object.is);
  const document = useTimeline((state) => state.document, Object.is);
  const pps = useTimeline((state) => state.pps);
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  const { plan, run } = useRegenerateSpan();
  const mediaTicks = useTimeline((state) => state.mediaTicks, Object.is);
  // Converting a region to plan is not free: only when the document, span or media lengths change.
  const planned = useMemo(() => plan(document, span, mediaTicks), [document, mediaTicks, plan, span]);
  const style = useMemo(
    () => ({ left: ticksToPx(span.start, pps), width: ticksToPx(span.end - span.start, pps) }),
    [pps, span.end, span.start]
  );
  const anchor = useRef<number | null>(null);
  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 || store.getSnapshot().tool !== 'range') {
        return;
      }
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      anchor.current = tickAt(event, store.getSnapshot().pps);
    },
    [store]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (anchor.current !== null) {
        store.setSpan(
          spanBetween(store.getSnapshot().document, item, anchor.current, tickAt(event, store.getSnapshot().pps))
        );
      }
    },
    [item, store]
  );
  const endDrag = useCallback(() => {
    anchor.current = null;
  }, []);
  // Prompt… shows the inspector and sends focus to its selection prompt once the menu has closed.
  const isPromptAsked = useRef(false);
  const openMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      event.preventDefault();
      event.stopPropagation();
      isPromptAsked.current = false;
      const timeline = event.currentTarget.closest('[role="region"]');
      const restoreFocus = () => {
        if (isPromptAsked.current) {
          requestAnimationFrame(() => timeline?.querySelector<HTMLElement>('[data-selection-prompt]')?.focus());
        }
      };
      menu.open({ ...getContextMenuPoint(event), restoreFocus });
    },
    [menu]
  );
  const askPrompt = useCallback(() => {
    isPromptAsked.current = true;
    store.setInspector(true);
  }, [store]);
  const regenerate = useCallback(() => {
    const current = store.getSnapshot().span;
    if (current) {
      void run(current);
    }
  }, [run, store]);

  return (
    <>
      <Box
        aria-label={t('widgets.timeline.span.label')}
        bg="accent.solid/30"
        borderColor="accent.solid"
        borderInlineWidth="2px"
        bottom="1"
        data-span=""
        position="absolute"
        role="group"
        style={style}
        tabIndex={0}
        top="1"
        zIndex="docked"
        css={SPAN_CSS}
        onContextMenu={openMenu}
        onLostPointerCapture={endDrag}
        onPointerCancel={endDrag}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
      />
      {shownAnchor ? (
        <AnchoredMenu
          anchor={shownAnchor}
          isOpen={menu.anchor !== null}
          onClose={menu.close}
          onExitComplete={releaseMenu}
        >
          <MenuActionItem
            icon={MessageSquareTextIcon}
            label={t('widgets.timeline.span.prompt')}
            value="prompt"
            onSelect={askPrompt}
          />
          <MenuActionItem
            icon={SparklesIcon}
            label={t('widgets.timeline.span.regenerate')}
            unavailableReason={'reason' in planned ? planned.reason : undefined}
            value="regenerate"
            onSelect={regenerate}
          />
        </AnchoredMenu>
      ) : null}
    </>
  );
};
