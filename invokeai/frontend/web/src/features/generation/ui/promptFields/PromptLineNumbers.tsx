/** A hidden mirror measures soft-wrap heights while numbering each logical line once. */

import type { BoxProps } from '@chakra-ui/react';
import type { CSSProperties, Ref } from 'react';

import { Box } from '@chakra-ui/react';
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';

const TABULAR_NUMS: CSSProperties = { fontVariantNumeric: 'tabular-nums' };

// Geometry goes inline: each distinct style-prop value would leave a CSS rule behind as the field resizes.
const getLineHeightStyle = (heightPx: number | undefined): CSSProperties | undefined =>
  heightPx ? { height: heightPx } : undefined;
/** The gap between the numbers and the text, in `ch`. The widest number itself starts on the field's text column. */
const GUTTER_GAP_CH = 1.5;

export interface PromptLineNumbersMetrics {
  fontFamily: BoxProps['fontFamily'];
  fontSize: BoxProps['fontSize'];
  lineHeight: BoxProps['lineHeight'];
  paddingInline: string;
  paddingBlock: string;
  /** The textarea's unrounded wrap width (`getTextareaWrapWidth`), so the mirror wraps identically. */
  wrapWidth: number | null;
}

/** Width the textarea must reserve on its leading edge for `lineCount` numbers. */
export const getLineNumberGutterCh = (lineCount: number): number =>
  String(Math.max(lineCount, 1)).length + GUTTER_GAP_CH;

export const PromptLineNumbers = ({
  columnRef,
  metrics,
  value,
}: {
  /** The numbers column; the textarea's scroll handler translates it, so scrolling re-renders nothing. */
  columnRef?: Ref<HTMLDivElement>;
  metrics: PromptLineNumbersMetrics;
  value: string;
}) => {
  const mirrorRef = useRef<HTMLDivElement | null>(null);
  const [lineHeights, setLineHeights] = useState<number[]>([]);
  const lines = useMemo(() => value.split('\n'), [value]);
  const gutterWidth = `${getLineNumberGutterCh(lines.length)}ch`;
  const gutterLaneWidth = `calc(${metrics.paddingInline} + ${gutterWidth})`;
  const mirrorStyle = useMemo(() => ({ width: metrics.wrapWidth ? metrics.wrapWidth : '100%' }), [metrics.wrapWidth]);
  const measureLineHeights = useCallback(() => {
    const mirror = mirrorRef.current;

    if (!mirror) {
      return;
    }

    const heights = [...mirror.children].map((child) => child.getBoundingClientRect().height);

    setLineHeights((current) =>
      current.length === heights.length && current.every((height, index) => height === heights[index])
        ? current
        : heights
    );
  }, []);

  // One observer for the mirror's lifetime: a resize that rewraps lines changes its height.
  useLayoutEffect(() => {
    const mirror = mirrorRef.current;

    if (!mirror) {
      return;
    }

    const resizeObserver = new ResizeObserver(measureLineHeights);

    resizeObserver.observe(mirror);

    return () => resizeObserver.disconnect();
  }, [measureLineHeights]);

  // An edit can rewrap one line into another without changing the mirror's height, so edits measure directly.
  useLayoutEffect(
    () => measureLineHeights(),
    [lines, measureLineHeights, metrics.wrapWidth, metrics.fontSize, metrics.lineHeight]
  );

  const sharedTextStyles = {
    fontFamily: metrics.fontFamily,
    fontSize: metrics.fontSize,
    lineHeight: metrics.lineHeight,
    overflowWrap: 'break-word',
    whiteSpace: 'pre-wrap',
  } as const;

  return (
    <>
      {/* visibility:hidden preserves measurable layout. */}
      <Box aria-hidden="true" inset="0" overflow="hidden" pointerEvents="none" position="absolute" visibility="hidden">
        <Box
          ref={mirrorRef}
          m="0"
          paddingBlock={metrics.paddingBlock}
          paddingInline={metrics.paddingInline}
          paddingInlineStart={`calc(${metrics.paddingInline} + ${gutterWidth})`}
          {...sharedTextStyles}
          style={mirrorStyle}
        >
          {lines.map((line, index) => (
            // Zero-width space so a blank line still occupies one row.
            <Box key={index} as="div" {...sharedTextStyles}>
              {line === '' ? '​' : line}
            </Box>
          ))}
        </Box>
      </Box>

      {/* ch units use the gutter container's own font metrics. */}
      <Box
        aria-hidden="true"
        // The textarea's own border width, so each number shares its line's baseline.
        borderColor="transparent"
        borderWidth="1px"
        bottom="0"
        boxSizing="content-box"
        fontFamily={metrics.fontFamily}
        fontSize={metrics.fontSize}
        left="0"
        overflow="hidden"
        pointerEvents="none"
        position="absolute"
        top="0"
        w={gutterLaneWidth}
        zIndex={2}
      >
        <Box
          ref={columnRef}
          color="fg.subtle"
          paddingBlock={metrics.paddingBlock}
          textAlign="end"
          w="full"
          {...sharedTextStyles}
          paddingInlineEnd={`${GUTTER_GAP_CH}ch`}
          style={TABULAR_NUMS}
        >
          {lines.map((_, index) => (
            <Box
              key={index}
              data-line-number={index + 1}
              {...sharedTextStyles}
              style={getLineHeightStyle(lineHeights[index])}
            >
              {index + 1}
            </Box>
          ))}
        </Box>
      </Box>
    </>
  );
};
