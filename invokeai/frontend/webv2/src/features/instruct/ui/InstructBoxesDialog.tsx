/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop -- one dialog at a time with a handful of boxes; nothing below memoizes. */
import type { ImageWithDims } from '@features/generation/contracts';
import type { EditBox, EditBoxAction, EditBoxRect } from '@features/generation/settings';
import type { PointerEvent } from 'react';

import { Box, HStack, Input, Portal, Spacer, Stack, Text } from '@chakra-ui/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { EDIT_BOX_GRID, nextEditBoxId, toEditBoxRect } from '@features/generation/settings';
import { Button, CloseButton, IconButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Trash2Icon } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** BFL: a new element in a box of about 40 × 25 pixels often did not appear. */
const SMALL_BOX_PX = { height: 25, width: 40 };
/** A drag shorter than this, in screen pixels, is a click, not a box. */
const MIN_DRAG_PX = 6;

const ACTION_COLORS: Record<EditBoxAction, string> = {
  change: 'border.info',
  keep: 'border.success',
  move: 'border.warning',
  remove: 'border.error',
};

interface Drag {
  /** The box a move target is drawn for; null draws a new box. */
  targetFor: string | null;
  /** The surface's size on screen, which the corners are measured in. */
  size: { width: number; height: number };
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

const toPercentStyle = ([top, left, bottom, right]: EditBoxRect) => ({
  height: `${((bottom - top) / EDIT_BOX_GRID) * 100}%`,
  left: `${(left / EDIT_BOX_GRID) * 100}%`,
  top: `${(top / EDIT_BOX_GRID) * 100}%`,
  width: `${((right - left) / EDIT_BOX_GRID) * 100}%`,
});

const BoxOutline = ({
  color,
  dashed = false,
  isSelected,
  label,
  rect,
}: {
  color: string;
  dashed?: boolean;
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
  const [selectedId, setSelectedId] = useState<string | null>(initialBoxes[0]?.id ?? null);
  // A move's target is drawn next; null adds a new box.
  const [targetFor, setTargetFor] = useState<string | null>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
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

  const beginDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) {
      return;
    }
    event.currentTarget.setPointerCapture?.(event.pointerId);
    const { x, y } = toPoint(event);
    const { height, width } = event.currentTarget.getBoundingClientRect();

    setDrag({ size: { height, width }, targetFor, x1: x, x2: x, y1: y, y2: y });
  };

  const continueDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (drag) {
      const { x, y } = toPoint(event);

      setDrag({ ...drag, x2: x, y2: y });
    }
  };

  const endDrag = () => {
    setDrag(null);

    if (!drag || Math.max(Math.abs(drag.x2 - drag.x1), Math.abs(drag.y2 - drag.y1)) < MIN_DRAG_PX) {
      return;
    }

    const rect = toEditBoxRect(drag, drag.size);

    if (drag.targetFor) {
      update(drag.targetFor, { target: rect });
      setTargetFor(null);

      return;
    }

    const id = nextEditBoxId(boxes);

    setBoxes((current) => [...current, { action: 'change', box: rect, description: '', id }]);
    setSelectedId(id);
  };

  const remove = (id: string) => {
    setBoxes((current) => current.filter((box) => box.id !== id));
    if (targetFor === id) {
      setTargetFor(null);
    }
  };

  const isSmall = (rect: EditBoxRect) =>
    ((rect[3] - rect[1]) / EDIT_BOX_GRID) * source.width < SMALL_BOX_PX.width ||
    ((rect[2] - rect[0]) / EDIT_BOX_GRID) * source.height < SMALL_BOX_PX.height;
  const hasSmallBox = boxes.some((box) => isSmall(box.box) || (box.target && isSmall(box.target)));
  const drawingRect = drag ? toEditBoxRect(drag, drag.size) : null;

  return (
    <Dialog.Root
      lazyMount
      open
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
                  aria-label={t('widgets.instruct.boxesTitle')}
                  aspectRatio={ratio}
                  bg="bg.muted"
                  cursor="crosshair"
                  data-testid="instruct-boxes-surface"
                  overflow="hidden"
                  position="relative"
                  role="application"
                  rounded="md"
                  style={{ touchAction: 'none' }}
                  userSelect="none"
                  w={`min(100%, ${50 * ratio}vh)`}
                  onPointerCancel={() => setDrag(null)}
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
                        isSelected={box.id === selectedId}
                        label={box.id}
                        rect={box.box}
                      />
                      {box.target ? (
                        <BoxOutline
                          color={ACTION_COLORS.move}
                          isSelected={box.id === selectedId}
                          label={`${box.id} →`}
                          rect={box.target}
                        />
                      ) : null}
                    </Box>
                  ))}
                  {drag && drawingRect ? (
                    <BoxOutline
                      color={drag.targetFor ? ACTION_COLORS.move : ACTION_COLORS.change}
                      isSelected
                      label={drag.targetFor ? `${drag.targetFor} →` : nextEditBoxId(boxes)}
                      rect={drawingRect}
                    />
                  ) : null}
                </Box>
                <Text color={targetFor ? 'fg.warning' : 'fg.muted'} fontSize="sm" role="status">
                  {targetFor
                    ? t('widgets.instruct.boxDrawTarget', { id: targetFor })
                    : boxes.length
                      ? t('widgets.instruct.boxesHint')
                      : t('widgets.instruct.boxesEmpty')}
                </Text>
                {boxes.map((box) => (
                  <Stack
                    key={box.id}
                    bg={box.id === selectedId ? 'bg.subtle' : undefined}
                    borderColor="border.subtle"
                    borderWidth="1px"
                    gap="2"
                    p="2"
                    rounded="md"
                    onFocus={() => setSelectedId(box.id)}
                    onPointerDown={() => setSelectedId(box.id)}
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
