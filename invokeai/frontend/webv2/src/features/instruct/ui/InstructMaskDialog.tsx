/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop -- one dialog at a time; its controls are plain elements, so nothing below memoizes. */
import type { ImageWithDims } from '@features/generation/contracts';
import type { PointerEvent, RefCallback } from 'react';

import { Box, HStack, Portal, Spacer, Stack, Text } from '@chakra-ui/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Slider } from '@platform/ui/Slider';
import { BrushIcon, EraserIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useInstructActions } from './InstructUiContext';

/** The overlay's paint; only its alpha is the mask, so any opaque color serves. */
const PAINT_COLOR = { b: 92, g: 72, r: 255 };
const PAINT_STYLE = `rgb(${PAINT_COLOR.r}, ${PAINT_COLOR.g}, ${PAINT_COLOR.b})`;

type Tool = 'brush' | 'eraser';

const loadImage = (src: string): Promise<HTMLImageElement> =>
  new Promise((resolve, reject) => {
    const image = new Image();

    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Could not load ${src}.`));
    // The API may be another origin; without CORS the canvas it is drawn on could not be read back.
    image.crossOrigin = 'anonymous';
    image.src = src;
  });

/** Paints a stored mask (white = keep, black = change) onto the overlay as paint where it changes. */
const paintStoredMask = (canvas: HTMLCanvasElement, mask: HTMLImageElement): void => {
  const context = canvas.getContext('2d', { willReadFrequently: true })!;

  context.drawImage(mask, 0, 0, canvas.width, canvas.height);
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  const { data } = pixels;

  for (let index = 0; index < data.length; index += 4) {
    data[index + 3] = 255 - data[index]!;
    data[index] = PAINT_COLOR.r;
    data[index + 1] = PAINT_COLOR.g;
    data[index + 2] = PAINT_COLOR.b;
  }
  context.putImageData(pixels, 0, 0);
};

const invertPaint = (canvas: HTMLCanvasElement): void => {
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  const { data } = pixels;

  for (let index = 0; index < data.length; index += 4) {
    data[index] = PAINT_COLOR.r;
    data[index + 1] = PAINT_COLOR.g;
    data[index + 2] = PAINT_COLOR.b;
    data[index + 3] = 255 - data[index + 3]!;
  }
  context.putImageData(pixels, 0, 0);
};

/** The overlay as the backend reads a mask: opaque grayscale, white = keep, black = change; null when nothing is painted. */
const exportMask = (canvas: HTMLCanvasElement): Promise<Blob | null> => {
  const pixels = canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, canvas.width, canvas.height);
  const { data } = pixels;
  let isPainted = false;

  for (let index = 0; index < data.length; index += 4) {
    const keep = 255 - data[index + 3]!;

    isPainted ||= keep < 255;
    data[index] = keep;
    data[index + 1] = keep;
    data[index + 2] = keep;
    data[index + 3] = 255;
  }

  if (!isPainted) {
    return Promise.resolve(null);
  }

  const output = document.createElement('canvas');

  output.width = canvas.width;
  output.height = canvas.height;
  output.getContext('2d')!.putImageData(pixels, 0, 0);

  return new Promise((resolve, reject) => {
    output.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('Could not export the mask.'))), 'image/png');
  });
};

export interface InstructMaskDialogProps {
  /** The image the area is painted over; the mask takes its size. */
  source: ImageWithDims;
  /** A mask painted before, to continue from. */
  initialMaskName: string | null;
  /** Takes the painted mask, or null when nothing is painted; resolves false when it could not be kept. */
  onApply: (mask: Blob | null) => Promise<boolean>;
  onClose: () => void;
}

/** Paints the area an Edit step may change over the image it edits. */
export const InstructMaskDialog = ({ initialMaskName, onApply, onClose, source }: InstructMaskDialogProps) => {
  const { t } = useTranslation();
  const { reportError } = useInstructActions();
  const longSide = Math.max(source.width, source.height);
  const maxBrush = Math.max(8, Math.round(longSide / 4));
  const [brushSize, setBrushSize] = useState(() => Math.max(1, Math.round(longSide / 20)));
  const [tool, setTool] = useState<Tool>('brush');
  const [isApplying, setIsApplying] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  // Paint waits for a stored mask: drawing it in replaces the overlay, strokes made before it included.
  const [isLoadingMask, setIsLoadingMask] = useState(initialMaskName !== null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastPoint = useRef<{ x: number; y: number } | null>(null);
  // The brush's footprint under the pointer, placed directly: a render per pointer move would redraw the whole dialog.
  const brushRef = useRef<HTMLDivElement | null>(null);

  // Sized once the element exists; a stored mask is drawn in when it has loaded.
  const canvasCallbackRef = useCallback<RefCallback<HTMLCanvasElement>>(
    (element) => {
      canvasRef.current = element;

      if (!element) {
        return;
      }

      element.width = source.width;
      element.height = source.height;

      if (initialMaskName) {
        loadImage(galleryImageUrls.full(initialMaskName))
          .then((mask) => {
            if (canvasRef.current === element) {
              paintStoredMask(element, mask);
            }
          })
          .catch(() => setLoadFailed(true))
          .finally(() => setIsLoadingMask(false));
      }
    },
    [initialMaskName, source.height, source.width]
  );

  const toCanvasPoint = (event: PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();

    return {
      x: ((event.clientX - rect.left) / rect.width) * source.width,
      y: ((event.clientY - rect.top) / rect.height) * source.height,
    };
  };

  const stroke = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const context = canvasRef.current?.getContext('2d', { willReadFrequently: true });

    if (!context) {
      return;
    }

    context.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over';
    context.strokeStyle = PAINT_STYLE;
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.lineWidth = brushSize;
    context.beginPath();
    context.moveTo(from.x, from.y);
    // A press without movement still leaves a dot: a zero-length round-capped line draws nothing in every engine.
    context.lineTo(to.x + (from.x === to.x && from.y === to.y ? 0.01 : 0), to.y);
    context.stroke();
  };

  const beginStroke = (event: PointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0 || isLoadingMask) {
      return;
    }
    event.currentTarget.setPointerCapture?.(event.pointerId);
    const point = toCanvasPoint(event);

    lastPoint.current = point;
    stroke(point, point);
  };

  const trackPointer = (event: PointerEvent<HTMLCanvasElement>) => {
    const brush = brushRef.current;

    if (!brush) {
      return;
    }

    const rect = event.currentTarget.getBoundingClientRect();
    const size = brushSize * (rect.width / source.width);

    brush.style.display = isLoadingMask ? 'none' : 'block';
    brush.style.width = `${size}px`;
    brush.style.height = `${size}px`;
    brush.style.left = `${event.clientX - rect.left - size / 2}px`;
    brush.style.top = `${event.clientY - rect.top - size / 2}px`;
  };

  const hideBrush = () => {
    if (brushRef.current) {
      brushRef.current.style.display = 'none';
    }
  };

  const continueStroke = (event: PointerEvent<HTMLCanvasElement>) => {
    trackPointer(event);
    const from = lastPoint.current;

    if (!from) {
      return;
    }

    const point = toCanvasPoint(event);

    stroke(from, point);
    lastPoint.current = point;
  };

  const endStroke = () => {
    lastPoint.current = null;
  };

  const clear = () => {
    const canvas = canvasRef.current;

    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  };

  const invert = () => {
    if (canvasRef.current) {
      invertPaint(canvasRef.current);
    }
  };

  const apply = async () => {
    const canvas = canvasRef.current;

    if (!canvas || isApplying || isLoadingMask) {
      return;
    }

    setIsApplying(true);

    try {
      if (await onApply(await exportMask(canvas))) {
        onClose();
      }
    } catch {
      reportError(t('widgets.instruct.maskUploadFailed'));
    } finally {
      setIsApplying(false);
    }
  };

  const toolOptions = useMemo(
    () => [
      { icon: BrushIcon, label: t('widgets.instruct.maskBrush'), value: 'brush' },
      { icon: EraserIcon, label: t('widgets.instruct.maskEraser'), value: 'eraser' },
    ],
    [t]
  );
  const brushValue = useMemo(() => [brushSize], [brushSize]);
  const ratio = source.width / source.height;

  return (
    <Dialog.Root
      lazyMount
      open
      size="lg"
      unmountOnExit
      onOpenChange={(event) => {
        if (!event.open && !isApplying) {
          onClose();
        }
      }}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <Dialog.Title>{t('widgets.instruct.maskTitle')}</Dialog.Title>
            </Dialog.Header>
            <Dialog.CloseTrigger asChild>
              <CloseButton disabled={isApplying} />
            </Dialog.CloseTrigger>
            <Dialog.Body>
              <Stack gap="3">
                <HStack gap="3">
                  <SegmentedControl
                    ariaLabel={t('widgets.instruct.maskBrush')}
                    isFullWidth={false}
                    options={toolOptions}
                    value={tool}
                    onChange={(value) => setTool(value as Tool)}
                  />
                  <Slider
                    aria-label={[t('widgets.instruct.maskBrushSize')]}
                    flex="1"
                    max={maxBrush}
                    min={1}
                    minW="24"
                    step={1}
                    value={brushValue}
                    onValueChange={({ value }) => setBrushSize(value[0] ?? brushSize)}
                  />
                  <Button disabled={isLoadingMask} size="sm" variant="outline" onClick={invert}>
                    {t('widgets.instruct.maskInvert')}
                  </Button>
                  <Button disabled={isLoadingMask} size="sm" variant="outline" onClick={clear}>
                    {t('widgets.instruct.maskClear')}
                  </Button>
                </HStack>
                <Box
                  alignSelf="center"
                  aspectRatio={ratio}
                  bg="bg.muted"
                  overflow="hidden"
                  position="relative"
                  rounded="md"
                  w={`min(100%, ${60 * ratio}vh)`}
                >
                  <img
                    alt={source.image_name}
                    draggable={false}
                    src={galleryImageUrls.full(source.image_name)}
                    style={{ height: '100%', objectFit: 'fill', position: 'absolute', width: '100%' }}
                  />
                  <canvas
                    ref={canvasCallbackRef}
                    aria-label={t('widgets.instruct.maskTitle')}
                    data-testid="instruct-mask-canvas"
                    style={{
                      cursor: 'crosshair',
                      height: '100%',
                      inset: 0,
                      opacity: 0.55,
                      position: 'absolute',
                      touchAction: 'none',
                      width: '100%',
                    }}
                    onPointerCancel={endStroke}
                    onPointerDown={beginStroke}
                    onPointerLeave={hideBrush}
                    onPointerMove={continueStroke}
                    onPointerUp={endStroke}
                  />
                  {/* The brush's footprint at its real size; the outline pair stays visible on light and dark images. */}
                  <Box
                    ref={brushRef}
                    borderColor="white"
                    borderStyle={tool === 'eraser' ? 'dashed' : 'solid'}
                    borderWidth="1px"
                    boxShadow="0 0 0 1px rgba(0, 0, 0, 0.6)"
                    data-testid="instruct-mask-brush"
                    display="none"
                    pointerEvents="none"
                    position="absolute"
                    rounded="full"
                  />
                </Box>
                <Text color={loadFailed ? 'fg.warning' : 'fg.muted'} fontSize="sm">
                  {loadFailed ? t('widgets.instruct.maskLoadFailed') : t('widgets.instruct.maskHint')}
                </Text>
              </Stack>
            </Dialog.Body>
            <Dialog.Footer>
              <Spacer />
              <Button disabled={isApplying} variant="ghost" onClick={onClose}>
                {t('common.cancel')}
              </Button>
              <Button disabled={isLoadingMask} loading={isApplying} onClick={() => void apply()}>
                {t('widgets.instruct.maskApply')}
              </Button>
            </Dialog.Footer>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
