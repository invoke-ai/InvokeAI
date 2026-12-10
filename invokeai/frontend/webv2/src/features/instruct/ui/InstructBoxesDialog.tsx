/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop -- one dialog at a time with a handful of boxes; nothing below memoizes. */
import type { ImageWithDims } from '@features/generation/contracts';
import type { EditBox, EditBoxAction, EditBoxRect } from '@features/generation/settings';
import type { KeyboardEvent, PointerEvent } from 'react';

import { Box, HStack, Input, Portal, Spacer, Stack, Text } from '@chakra-ui/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { EDIT_BOX_GRID, nextEditBoxId, toEditBoxRect } from '@features/generation/settings';
import { Button, CloseButton, IconButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Scrollable } from '@platform/ui/Scrollable';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Trash2Icon } from 'lucide-react';
import { useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** BFL: a new element in a box of about 40 × 25 pixels often did not appear. */
const SMALL_BOX_PX = { height: 25, width: 40 };
/** A drag shorter than this, in screen pixels, is a click, not a box. */
const MIN_DRAG_PX = 6;
/** How close to a selected box's edge, in screen pixels, a press resizes it instead of moving it. */
const HANDLE_PX = 8;
/** Arrow keys move a box this many grid steps; with Shift, ten times as far. */
const NUDGE = 5;

const ACTION_COLORS: Record<EditBoxAction, string> = {
  change: 'border.info',
  keep: 'border.success',
  move: 'border.warning',
  remove: 'border.error',
};

/** A box's own rectangle, or the one a move takes it to. */
type Part = 'box' | 'target';
type Handle = 'n' | 's' | 'e' | 'w' | 'ne' | 'nw' | 'se' | 'sw';

interface Selection {
  id: string;
  part: Part;
}

interface Pointer {
  /** The surface's size on screen, which the corners are measured in. */
  size: { width: number; height: number };
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  /** Once past the click distance, a drag follows the pointer even back near where it began. */
  isDragging: boolean;
  /** The pointer that began it; events of any other (a second finger, a pen) are not this drag's. */
  pointerId: number;
}

type Drag =
  /** A new box, or the target of the box `targetFor` names; released as a click, it selects `selects` instead. */
  | (Pointer & { kind: 'draw'; selects: Selection | null; targetFor: string | null })
  /** An existing rectangle dragged by its body (`handle` null) or by an edge or corner. */
  | (Pointer & { kind: 'edit'; handle: Handle | null; selection: Selection; start: EditBoxRect });

const HANDLE_CURSORS: Record<Handle, string> = {
  e: 'ew-resize',
  n: 'ns-resize',
  ne: 'nesw-resize',
  nw: 'nwse-resize',
  s: 'ns-resize',
  se: 'nwse-resize',
  sw: 'nesw-resize',
  w: 'ew-resize',
};

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

/** The rectangle moved by a grid offset, its size kept and clamped into the image. */
const shiftRect = ([top, left, bottom, right]: EditBoxRect, dx: number, dy: number): EditBoxRect => {
  const height = bottom - top;
  const width = right - left;
  const nextTop = clamp(Math.round(top + dy), 0, EDIT_BOX_GRID - height);
  const nextLeft = clamp(Math.round(left + dx), 0, EDIT_BOX_GRID - width);

  return [nextTop, nextLeft, nextTop + height, nextLeft + width];
};

/** The rectangle with the dragged edges moved by a grid offset; past the opposite edge it turns over, never to nothing. */
const resizeRect = ([top, left, bottom, right]: EditBoxRect, handle: Handle, dx: number, dy: number): EditBoxRect =>
  toEditBoxRect(
    {
      x1: handle.includes('w') ? left + dx : left,
      x2: handle.includes('e') ? right + dx : right,
      y1: handle.includes('n') ? top + dy : top,
      y2: handle.includes('s') ? bottom + dy : bottom,
    },
    { height: EDIT_BOX_GRID, width: EDIT_BOX_GRID }
  );

const toScreen = ([top, left, bottom, right]: EditBoxRect, size: { width: number; height: number }) => ({
  bottom: (bottom / EDIT_BOX_GRID) * size.height,
  left: (left / EDIT_BOX_GRID) * size.width,
  right: (right / EDIT_BOX_GRID) * size.width,
  top: (top / EDIT_BOX_GRID) * size.height,
});

/** The edge or corner of `rect` within reach of a point, both measured on screen; null when none is. */
const findHandle = (
  rect: EditBoxRect,
  { x, y }: { x: number; y: number },
  size: { width: number; height: number }
): Handle | null => {
  const box = toScreen(rect, size);

  if (x < box.left - HANDLE_PX || x > box.right + HANDLE_PX || y < box.top - HANDLE_PX || y > box.bottom + HANDLE_PX) {
    return null;
  }

  // Reaching in at most a third of a side, so a small box keeps a middle to drag it by; outside the full reach.
  const depthX = Math.min(HANDLE_PX, (box.right - box.left) / 3);
  const depthY = Math.min(HANDLE_PX, (box.bottom - box.top) / 3);
  const vertical = y <= box.top + depthY ? 'n' : y >= box.bottom - depthY ? 's' : '';
  const horizontal = x <= box.left + depthX ? 'w' : x >= box.right - depthX ? 'e' : '';

  return `${vertical}${horizontal}` ? (`${vertical}${horizontal}` as Handle) : null;
};

const isInside = (rect: EditBoxRect, { x, y }: { x: number; y: number }, size: { width: number; height: number }) => {
  const box = toScreen(rect, size);

  return x >= box.left && x <= box.right && y >= box.top && y <= box.bottom;
};

const isPastClick = (pointer: Pointer) =>
  pointer.isDragging || Math.max(Math.abs(pointer.x2 - pointer.x1), Math.abs(pointer.y2 - pointer.y1)) >= MIN_DRAG_PX;

/** Where an edit drag puts its rectangle. */
const editedRect = (drag: Extract<Drag, { kind: 'edit' }>): EditBoxRect => {
  const dx = ((drag.x2 - drag.x1) / drag.size.width) * EDIT_BOX_GRID;
  const dy = ((drag.y2 - drag.y1) / drag.size.height) * EDIT_BOX_GRID;

  return drag.handle ? resizeRect(drag.start, drag.handle, dx, dy) : shiftRect(drag.start, dx, dy);
};

const getRect = (box: EditBox, part: Part): EditBoxRect | undefined => (part === 'box' ? box.box : box.target);

const toPercentStyle = ([top, left, bottom, right]: EditBoxRect) => ({
  height: `${((bottom - top) / EDIT_BOX_GRID) * 100}%`,
  left: `${(left / EDIT_BOX_GRID) * 100}%`,
  top: `${(top / EDIT_BOX_GRID) * 100}%`,
  width: `${((right - left) / EDIT_BOX_GRID) * 100}%`,
});

const HANDLE_POSITIONS = [
  { left: '0', top: '0' },
  { left: '100%', top: '0' },
  { left: '0', top: '100%' },
  { left: '100%', top: '100%' },
] as const;

const BoxOutline = ({
  color,
  dashed = false,
  hasHandles = false,
  isSelected,
  label,
  rect,
}: {
  color: string;
  dashed?: boolean;
  /** Marks the corners of the rectangle a drag resizes. */
  hasHandles?: boolean;
  isSelected: boolean;
  label: string;
  rect: EditBoxRect;
}) => (
  <Box
    borderColor={color}
    borderStyle={dashed ? 'dashed' : 'solid'}
    borderWidth={isSelected ? '3px' : '2px'}
    pointerEvents="none"
    position="absolute"
    rounded="xs"
    style={toPercentStyle(rect)}
  >
    <Text
      bg="bg.panel"
      color="fg"
      fontFamily="mono"
      fontSize="xs"
      left="0"
      lineHeight="1"
      position="absolute"
      px="1"
      py="0.5"
      roundedBottomRight="xs"
      top="0"
    >
      {label}
    </Text>
    {hasHandles
      ? HANDLE_POSITIONS.map((position) => (
          <Box
            key={`${position.left}-${position.top}`}
            bg="bg.panel"
            borderColor={color}
            borderWidth="2px"
            boxSize="2.5"
            position="absolute"
            style={{ ...position, transform: 'translate(-50%, -50%)' }}
          />
        ))
      : null}
  </Box>
);

export interface InstructBoxesDialogProps {
  /** The image the boxes are drawn on. */
  source: ImageWithDims;
  initialBoxes: readonly EditBox[];
  /** Takes the boxes; an empty list removes them. */
  onApply: (boxes: EditBox[]) => void;
  onClose: () => void;
}

/** Places elements with boxes over the image a FLUX.3 Edit step edits; the step writes them into its prompt. */
export const InstructBoxesDialog = ({ initialBoxes, onApply, onClose, source }: InstructBoxesDialogProps) => {
  const { t } = useTranslation();
  const [boxes, setBoxes] = useState<EditBox[]>(() => initialBoxes.map((box) => ({ ...box })));
  // Nothing at first: a press then draws, even over a box that covers the image, until a click selects one.
  const [selection, setSelection] = useState<Selection | null>(null);
  // A target that is gone (Move changed to another action) leaves its box selected.
  const selectedBox = selection ? boxes.find((box) => box.id === selection.id) : undefined;
  const active: Selection | null =
    selection && selectedBox
      ? { id: selection.id, part: getRect(selectedBox, selection.part) ? selection.part : 'box' }
      : null;
  const selectedId = active?.id ?? null;
  const hintId = useId();
  // The cursor the surface shows over what a press there would grab.
  const [cursor, setCursor] = useState('crosshair');
  // A move's target is drawn next; null adds a new box.
  const [targetFor, setTargetFor] = useState<string | null>(null);
  // The handlers read the ref: `lostpointercapture` follows `pointerup` before the state of that release renders.
  const [drag, setDragState] = useState<Drag | null>(null);
  const dragRef = useRef<Drag | null>(null);
  const setDrag = (next: Drag | null) => {
    dragRef.current = next;
    setDragState(next);
  };
  const ratio = source.width / source.height;

  const actionOptions = useMemo(
    () =>
      (['change', 'keep', 'move', 'remove'] as const).map((value) => ({
        label: t(`widgets.instruct.boxAction.${value}`),
        value,
      })),
    [t]
  );

  const update = (id: string, patch: Partial<EditBox>) =>
    setBoxes((current) =>
      current.map((box) => {
        if (box.id !== id) {
          return box;
        }

        const { target, ...next } = { ...box, ...patch };

        return next.action === 'move' && target ? { ...next, target } : next;
      })
    );

  const toPoint = (event: PointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();

    return {
      x: Math.min(rect.width, Math.max(0, event.clientX - rect.left)),
      y: Math.min(rect.height, Math.max(0, event.clientY - rect.top)),
    };
  };

  /**
   * What a press grabs: the selected rectangle, by an edge or corner or by its body, wherever it overlaps others; else
   * the topmost rectangle under it, which a click selects and a drag draws over.
   */
  const findGrab = (point: { x: number; y: number }, size: { width: number; height: number }) => {
    const selectedRect = active && selectedBox ? getRect(selectedBox, active.part) : undefined;

    if (active && selectedRect) {
      const handle = findHandle(selectedRect, point, size);

      if (handle || isInside(selectedRect, point, size)) {
        return { handle, kind: 'edit', rect: selectedRect, selection: active } as const;
      }
    }

    for (const box of [...boxes].reverse()) {
      for (const part of ['target', 'box'] as const) {
        const rect = getRect(box, part);

        if (rect && isInside(rect, point, size)) {
          return { kind: 'select', selection: { id: box.id, part } } as const;
        }
      }
    }

    return null;
  };

  const setRect = ({ id, part }: Selection, rect: EditBoxRect) =>
    update(id, part === 'box' ? { box: rect } : { target: rect });

  const beginDrag = (event: PointerEvent<HTMLDivElement>) => {
    // One drag at a time: a second pointer (another finger) waits for it.
    if (event.button !== 0 || dragRef.current) {
      return;
    }
    event.currentTarget.setPointerCapture?.(event.pointerId);
    // Arrow keys and Delete act on what was pressed last.
    event.currentTarget.focus({ preventScroll: true });
    const point = toPoint(event);
    const { height, width } = event.currentTarget.getBoundingClientRect();
    const pointer = {
      isDragging: false,
      pointerId: event.pointerId,
      size: { height, width },
      x1: point.x,
      x2: point.x,
      y1: point.y,
      y2: point.y,
    };
    // While a move's target is drawn, every press draws it.
    const grab = targetFor ? null : findGrab(point, pointer.size);

    if (grab?.kind === 'edit') {
      setDrag({ ...pointer, handle: grab.handle, kind: 'edit', selection: grab.selection, start: grab.rect });

      return;
    }

    setDrag({ ...pointer, kind: 'draw', selects: grab?.selection ?? null, targetFor });
  };

  const continueDrag = (event: PointerEvent<HTMLDivElement>) => {
    const point = toPoint(event);
    const drag = dragRef.current;

    if (drag && drag.pointerId !== event.pointerId) {
      return;
    }

    if (!drag) {
      const { height, width } = event.currentTarget.getBoundingClientRect();
      const grab = targetFor ? null : findGrab(point, { height, width });

      setCursor(grab?.kind === 'edit' ? (grab.handle ? HANDLE_CURSORS[grab.handle] : 'move') : 'crosshair');

      return;
    }

    const moved = { ...drag, x2: point.x, y2: point.y };
    const next = { ...moved, isDragging: isPastClick(moved) };

    setDrag(next);

    if (next.kind === 'edit' && isPastClick(next)) {
      setRect(next.selection, editedRect(next));
    }
  };

  /** A drag the browser took away (a gesture, a lost capture) leaves what it moved where it was. */
  const cancelDrag = (event: PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;

    if (drag?.pointerId !== event.pointerId) {
      return;
    }

    if (drag?.kind === 'edit') {
      setRect(drag.selection, drag.start);
    }
    setDrag(null);
  };

  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    const pressed = dragRef.current;

    if (!pressed || pressed.pointerId !== event.pointerId) {
      return;
    }

    setDrag(null);

    const point = toPoint(event);
    const drag = { ...pressed, x2: point.x, y2: point.y };

    if (drag.kind === 'edit') {
      if (isPastClick(drag)) {
        setRect(drag.selection, editedRect(drag));
      } else if (!drag.handle) {
        // A click on the selected box lets it go, so a box covering the image can be drawn over too.
        setSelection(null);
      }

      return;
    }

    if (!isPastClick(drag)) {
      // A click selects the rectangle under it, or nothing.
      setSelection(drag.selects);

      return;
    }

    const rect = toEditBoxRect(drag, drag.size);

    if (drag.targetFor) {
      update(drag.targetFor, { target: rect });
      setTargetFor(null);
      setSelection({ id: drag.targetFor, part: 'target' });

      return;
    }

    const id = nextEditBoxId(boxes);

    setBoxes((current) => [...current, { action: 'change', box: rect, description: '', id }]);
    setSelection({ id, part: 'box' });
  };

  const remove = (id: string) => {
    setBoxes((current) => current.filter((box) => box.id !== id));
    if (targetFor === id) {
      setTargetFor(null);
    }
    if (selectedId === id) {
      setSelection(null);
    }
  };

  // Only the surface takes keys (nothing inside it is focusable), so typing in the list below is never caught here.
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const rect = active && selectedBox ? getRect(selectedBox, active.part) : undefined;

    if (!active || !rect || dragRef.current) {
      return;
    }

    if (event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault();
      remove(active.id);

      return;
    }

    const step = event.shiftKey ? NUDGE * 10 : NUDGE;
    const offset = (
      { ArrowDown: [0, step], ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step] } as Record<
        string,
        readonly [number, number] | undefined
      >
    )[event.key];

    if (offset) {
      event.preventDefault();
      setRect(active, shiftRect(rect, offset[0], offset[1]));
    }
  };

  // A row selects its box, keeping the target selected when that was.
  const selectRow = (id: string) => setSelection((current) => (current?.id === id ? current : { id, part: 'box' }));

  const isSmall = (rect: EditBoxRect) =>
    ((rect[3] - rect[1]) / EDIT_BOX_GRID) * source.width < SMALL_BOX_PX.width ||
    ((rect[2] - rect[0]) / EDIT_BOX_GRID) * source.height < SMALL_BOX_PX.height;
  const hasSmallBox = boxes.some((box) => isSmall(box.box) || (box.target && isSmall(box.target)));
  const drawingRect = drag?.kind === 'draw' ? toEditBoxRect(drag, drag.size) : null;

  return (
    <Dialog.Root
      lazyMount
      open
      // Top-aligned, so the image stays put under the pointer while the list below it grows.
      placement="top"
      size="lg"
      unmountOnExit
      onOpenChange={(event) => {
        if (!event.open) {
          onClose();
        }
      }}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <Dialog.Title>{t('widgets.instruct.boxesTitle')}</Dialog.Title>
            </Dialog.Header>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
            <Dialog.Body>
              <Stack gap="3">
                <Box
                  alignSelf="center"
                  aria-describedby={hintId}
                  aria-label={t('widgets.instruct.boxesTitle')}
                  aspectRatio={ratio}
                  bg="bg.muted"
                  cursor={drag?.kind === 'edit' ? (drag.handle ? HANDLE_CURSORS[drag.handle] : 'move') : cursor}
                  data-testid="instruct-boxes-surface"
                  focusVisibleRing="outside"
                  overflow="hidden"
                  position="relative"
                  role="application"
                  rounded="md"
                  style={{ touchAction: 'none' }}
                  tabIndex={0}
                  userSelect="none"
                  w={`min(100%, ${50 * ratio}vh)`}
                  onKeyDown={onKeyDown}
                  onLostPointerCapture={cancelDrag}
                  onPointerCancel={cancelDrag}
                  onPointerDown={beginDrag}
                  onPointerMove={continueDrag}
                  onPointerUp={endDrag}
                >
                  <img
                    alt={source.image_name}
                    draggable={false}
                    src={galleryImageUrls.full(source.image_name)}
                    style={{ height: '100%', objectFit: 'fill', position: 'absolute', width: '100%' }}
                  />
                  {boxes.map((box) => (
                    <Box key={box.id}>
                      <BoxOutline
                        color={ACTION_COLORS[box.action]}
                        dashed={box.action === 'move' || box.action === 'remove'}
                        hasHandles={box.id === selectedId && active?.part === 'box'}
                        isSelected={box.id === selectedId}
                        label={box.id}
                        rect={box.box}
                      />
                      {box.target ? (
                        <BoxOutline
                          color={ACTION_COLORS.move}
                          hasHandles={box.id === selectedId && active?.part === 'target'}
                          isSelected={box.id === selectedId}
                          label={`${box.id} →`}
                          rect={box.target}
                        />
                      ) : null}
                    </Box>
                  ))}
                  {drag?.kind === 'draw' && drawingRect ? (
                    <BoxOutline
                      color={drag.targetFor ? ACTION_COLORS.move : ACTION_COLORS.change}
                      isSelected
                      label={drag.targetFor ? `${drag.targetFor} →` : nextEditBoxId(boxes)}
                      rect={drawingRect}
                    />
                  ) : null}
                </Box>
                <Text color={targetFor ? 'fg.warning' : 'fg.muted'} fontSize="sm" id={hintId} role="status">
                  {targetFor
                    ? t('widgets.instruct.boxDrawTarget', { id: targetFor })
                    : boxes.length
                      ? t('widgets.instruct.boxesHint')
                      : t('widgets.instruct.boxesEmpty')}
                </Text>
                {/* The list scrolls on its own, so a growing list never pushes the dialog or the image. */}
                <Scrollable label={t('widgets.instruct.boxesList')} maxH="30vh">
                  <Stack gap="2">
                    {boxes.map((box) => (
                      <Stack
                        key={box.id}
                        bg={box.id === selectedId ? 'bg.subtle' : undefined}
                        borderColor="border.subtle"
                        borderWidth="1px"
                        gap="2"
                        p="2"
                        rounded="md"
                        onFocus={() => selectRow(box.id)}
                        onPointerDown={() => selectRow(box.id)}
                      >
                        <HStack gap="2">
                          <Text fontFamily="mono" fontSize="sm" minW="12">
                            {box.id}
                          </Text>
                          <Spacer />
                          {box.action === 'move' ? (
                            <Button size="xs" variant="outline" onClick={() => setTargetFor(box.id)}>
                              {box.target ? t('widgets.instruct.boxRedrawTarget') : t('widgets.instruct.boxSetTarget')}
                            </Button>
                          ) : null}
                          <IconButton
                            aria-label={t('widgets.instruct.boxRemove', { id: box.id })}
                            size="xs"
                            tooltip={t('widgets.instruct.boxRemove', { id: box.id })}
                            variant="ghost"
                            onClick={() => remove(box.id)}
                          >
                            <Trash2Icon />
                          </IconButton>
                        </HStack>
                        <SegmentedControl
                          ariaLabel={t('widgets.instruct.boxActionLabel', { id: box.id })}
                          options={actionOptions}
                          value={box.action}
                          onChange={(value) => {
                            const action = value as EditBoxAction;

                            update(box.id, { action });
                            setTargetFor(action === 'move' && !box.target ? box.id : null);
                          }}
                        />
                        <Input
                          aria-label={t('widgets.instruct.boxDescriptionLabel', { id: box.id })}
                          placeholder={t(`widgets.instruct.boxDescription.${box.action}`)}
                          size="sm"
                          value={box.description}
                          onChange={(event) => update(box.id, { description: event.target.value })}
                        />
                      </Stack>
                    ))}
                  </Stack>
                </Scrollable>
                {hasSmallBox ? (
                  <Text color="fg.warning" fontSize="sm">
                    {t('widgets.instruct.boxesSmall')}
                  </Text>
                ) : null}
              </Stack>
            </Dialog.Body>
            <Dialog.Footer>
              <Spacer />
              <Button variant="ghost" onClick={onClose}>
                {t('common.cancel')}
              </Button>
              <Button
                onClick={() => {
                  onApply(boxes.map((box) => ({ ...box, description: box.description.trim() })));
                  onClose();
                }}
              >
                {t('widgets.instruct.boxesApply')}
              </Button>
            </Dialog.Footer>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
