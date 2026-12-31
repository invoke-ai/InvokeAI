import type { PromptSyntaxProfile } from '@features/generation/core/prompt/compel';
import type { ResizableTextareaProps } from '@platform/ui';
import type { MouseEvent, Ref, UIEvent } from 'react';

import { Box } from '@chakra-ui/react';
import { PROMPT_ATTENTION_TARGET_PROPS } from '@features/generation/ui/promptFields/promptAttentionHotkeys';
import { getTextareaWrapWidth } from '@features/generation/ui/promptFields/promptCaret';
import { HighlightedPrompt, MAX_HIGHLIGHTED_PROMPT_LENGTH } from '@features/generation/ui/promptFields/PromptHighlight';
import { getLineNumberGutterCh, PromptLineNumbers } from '@features/generation/ui/promptFields/PromptLineNumbers';
import { ResizableTextarea } from '@platform/ui';
import { PROMPT_FONT_SIZE } from '@theme/scale';
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';
const PROMPT_TEXTAREA_LINE_HEIGHT = '1.6';
/** Layout moves in 1/64 px steps; a smaller difference in the parsed width is not a resize. */
const WRAP_WIDTH_EPSILON_PX = 0.01;
// Use literal lengths; fractional Chakra spacing variables fail inside calc.
const PROMPT_TEXTAREA_PX = '0.625rem';
const PROMPT_TEXTAREA_PY = '0.5rem';

const PROMPT_TEXTAREA_FORCED_COLORS_CSS = { '@media (forced-colors: active)': { display: 'none' } };
const PROMPT_TEXTAREA_HIGHLIGHTED_CSS = {
  '&::selection': { color: 'transparent', WebkitTextFillColor: 'transparent' },
  '@media (forced-colors: active)': {
    WebkitTextFillColor: 'CanvasText',
    backgroundColor: 'Field',
    color: 'CanvasText',
  },
  WebkitTextFillColor: 'transparent',
};

/**
 * Whether the selected syntax profile can be edited here. `edit` highlights it and lets the weighting keys rewrite it;
 * `highlight` only highlights it, for text not yet bound to a model; `none` leaves it plain because the model reads
 * the prompt as written.
 */
type PromptAttentionSyntax = 'edit' | 'highlight' | 'none';

interface PromptTextareaProps extends Omit<ResizableTextareaProps, 'underlay'> {
  attentionSyntax?: PromptAttentionSyntax;
  syntaxProfile?: PromptSyntaxProfile;
  /** Dynamic expansion affects weighting shortcuts even when highlighting is off. */
  highlightDynamicPrompts?: boolean;
  /** Resolvable wildcard names; an unknown `__name__` is underlined as an error. */
  knownWildcards?: ReadonlySet<string>;
  showSyntaxHighlighting: boolean;
  /** Number logical lines in a leading gutter, the way an editor does. */
  showLineNumbers?: boolean;
  /** value must equal the concatenated chunks, and the input must be readOnly. */
  templateChunks?: [string, string, string] | null;
  /** Leaves the merged view `templateChunks` shows; called for a click in it that selects nothing. */
  onExitMergedView?: () => void;
  value: string;
}

const setRef = (ref: Ref<HTMLTextAreaElement> | undefined, element: HTMLTextAreaElement | null): void => {
  if (!ref) {
    return;
  }

  if (typeof ref === 'function') {
    ref(element);
    return;
  }

  (ref as { current: HTMLTextAreaElement | null }).current = element;
};

const readSelection = (textarea: HTMLTextAreaElement): string => `${textarea.selectionStart}:${textarea.selectionEnd}`;

/** Follows the textarea's scroll on the element itself: a re-render per scroll frame would rebuild the highlight. */
const followScroll = (element: HTMLElement | null, textarea: HTMLTextAreaElement | null, axes: 'both' | 'vertical') => {
  if (element) {
    const left = axes === 'both' ? -(textarea?.scrollLeft ?? 0) : 0;

    element.style.transform = `translate(${left}px, ${-(textarea?.scrollTop ?? 0)}px)`;
  }
};

export const PromptTextarea = ({
  attentionSyntax = 'highlight',
  syntaxProfile = 'compel',
  fontFamily = 'mono',
  fontSize,
  highlightDynamicPrompts = false,
  knownWildcards,
  lineHeight,
  onClick,
  onExitMergedView,
  onMouseDown,
  onScroll,
  showLineNumbers = false,
  showSyntaxHighlighting,
  templateChunks = null,
  textareaRef,
  value,
  ...props
}: PromptTextareaProps) => {
  const localTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const highlightTextRef = useRef<HTMLElement | null>(null);
  const lineNumberColumnRef = useRef<HTMLDivElement | null>(null);
  const syncWrapWidthRef = useRef<(() => void) | null>(null);
  const [textareaWrapWidth, setTextareaWrapWidth] = useState<number | null>(null);
  const isWithinHighlightBudget = value.length > 0 && value.length <= MAX_HIGHLIGHTED_PROMPT_LENGTH;
  const readsAttention = attentionSyntax !== 'none' && syntaxProfile !== 'none';
  const editsAttention = attentionSyntax === 'edit' && readsAttention;
  const highlightsSyntax = showSyntaxHighlighting && (readsAttention || highlightDynamicPrompts);
  // Template chunk emphasis is independent of the syntax-highlighting preference.
  const shouldHighlight = (highlightsSyntax || templateChunks !== null) && isWithinHighlightBudget;
  const effectiveFontSize = fontSize ?? PROMPT_FONT_SIZE;
  const effectiveLineHeight = lineHeight ?? PROMPT_TEXTAREA_LINE_HEIGHT;
  // The gutter widens with the line count, and the text has to start clear of it.
  const gutterCh = showLineNumbers ? getLineNumberGutterCh(value.split('\n').length) : 0;
  const paddingInlineStart = showLineNumbers ? `calc(${PROMPT_TEXTAREA_PX} + ${gutterCh}ch)` : undefined;

  const highlightOptions = useMemo(
    () => ({
      syntaxProfile: readsAttention ? syntaxProfile : ('none' as const),
      dynamicPrompts: highlightDynamicPrompts,
      knownWildcards,
    }),
    [readsAttention, syntaxProfile, highlightDynamicPrompts, knownWildcards]
  );

  const needsMirror = shouldHighlight || showLineNumbers;

  useLayoutEffect(() => {
    if (!needsMirror || !localTextareaRef.current) {
      return;
    }

    const textarea = localTextareaRef.current;
    // Live: it reflects later layout, so one lookup serves every measurement while the mirror shows.
    const computed = window.getComputedStyle(textarea);
    const syncWrapWidth = () => {
      const nextWidth = getTextareaWrapWidth(textarea, computed);

      setTextareaWrapWidth((currentWidth) =>
        currentWidth !== null && Math.abs(currentWidth - nextWidth) < WRAP_WIDTH_EPSILON_PX ? currentWidth : nextWidth
      );
    };
    const resizeObserver = new ResizeObserver(syncWrapWidth);

    syncWrapWidthRef.current = syncWrapWidth;
    syncWrapWidth();
    resizeObserver.observe(textarea);
    window.addEventListener('resize', syncWrapWidth);

    return () => {
      syncWrapWidthRef.current = null;
      resizeObserver.disconnect();
      window.removeEventListener('resize', syncWrapWidth);
    };
  }, [needsMirror]);

  // Typing can add or remove a vertical scrollbar, which narrows the wrap box without resizing the textarea.
  useLayoutEffect(() => syncWrapWidthRef.current?.(), [value]);

  const handleTextareaRef = useCallback(
    (element: HTMLTextAreaElement | null) => {
      localTextareaRef.current = element;
      setRef(textareaRef, element);
    },
    [textareaRef]
  );

  const handleScroll = useCallback(
    (event: UIEvent<HTMLTextAreaElement>) => {
      followScroll(highlightTextRef.current, event.currentTarget, 'both');
      followScroll(lineNumberColumnRef.current, event.currentTarget, 'vertical');
      onScroll?.(event);
    },
    [onScroll]
  );
  // A mirror that mounts while the textarea is scrolled starts where the text is.
  const handleHighlightTextRef = useCallback((element: HTMLElement | null) => {
    highlightTextRef.current = element;
    followScroll(element, localTextareaRef.current, 'both');
  }, []);
  const handleLineNumberColumnRef = useCallback((element: HTMLDivElement | null) => {
    lineNumberColumnRef.current = element;
    followScroll(element, localTextareaRef.current, 'vertical');
  }, []);

  const selectionAtMouseDownRef = useRef('');

  const handleMouseDown = useCallback(
    (event: MouseEvent<HTMLTextAreaElement>) => {
      selectionAtMouseDownRef.current = readSelection(event.currentTarget);
      onMouseDown?.(event);
    },
    [onMouseDown]
  );

  // A gesture that selected text to copy stays. Compared with mouse down, not tested for empty: a click on a selection
  // collapses it only after the click event.
  const handleClick = useCallback(
    (event: MouseEvent<HTMLTextAreaElement>) => {
      const textarea = event.currentTarget;
      const selected =
        textarea.selectionStart !== textarea.selectionEnd &&
        readSelection(textarea) !== selectionAtMouseDownRef.current;

      if (templateChunks && !selected) {
        onExitMergedView?.();
      }

      onClick?.(event);
    },
    [onClick, onExitMergedView, templateChunks]
  );

  const lineNumberMetrics = useMemo(
    () => ({
      fontFamily,
      fontSize: effectiveFontSize,
      lineHeight: effectiveLineHeight,
      paddingBlock: PROMPT_TEXTAREA_PY,
      paddingInline: PROMPT_TEXTAREA_PX,
      wrapWidth: textareaWrapWidth,
    }),
    [effectiveFontSize, effectiveLineHeight, fontFamily, textareaWrapWidth]
  );

  // Inline: each distinct style-prop width would leave a CSS rule behind as the field resizes.
  const highlightTextStyle = useMemo(
    () => ({ width: textareaWrapWidth ? textareaWrapWidth : '100%' }),
    [textareaWrapWidth]
  );

  const highlightUnderlay = useMemo(
    () =>
      shouldHighlight ? (
        <Box
          aria-hidden="true"
          borderColor="transparent"
          borderRadius="md"
          borderWidth="1px"
          color="fg"
          inset="0"
          overflow="hidden"
          pointerEvents="none"
          position="absolute"
          zIndex={0}
          css={PROMPT_TEXTAREA_FORCED_COLORS_CSS}
        >
          <Box
            ref={handleHighlightTextRef}
            as="pre"
            fontFamily={fontFamily}
            fontSize={effectiveFontSize}
            lineHeight={effectiveLineHeight}
            m="0"
            minH="100%"
            overflowWrap="break-word"
            paddingBlock={PROMPT_TEXTAREA_PY}
            paddingInline={PROMPT_TEXTAREA_PX}
            paddingInlineStart={paddingInlineStart}
            style={highlightTextStyle}
            whiteSpace="pre-wrap"
          >
            {templateChunks ? (
              <>
                <Box as="span" color="fg.subtle">
                  {templateChunks[0]}
                </Box>
                {highlightsSyntax ? (
                  <HighlightedPrompt options={highlightOptions} prompt={templateChunks[1]} />
                ) : (
                  templateChunks[1]
                )}
                <Box as="span" color="fg.subtle">
                  {templateChunks[2]}
                </Box>
              </>
            ) : (
              <HighlightedPrompt options={highlightOptions} prompt={value} />
            )}
            {value.endsWith('\n') ? '\u200b' : null}
          </Box>
        </Box>
      ) : null,
    [
      effectiveFontSize,
      effectiveLineHeight,
      fontFamily,
      handleHighlightTextRef,
      highlightOptions,
      highlightTextStyle,
      highlightsSyntax,
      paddingInlineStart,
      shouldHighlight,
      templateChunks,
      value,
    ]
  );

  const underlay = useMemo(
    () =>
      needsMirror ? (
        <>
          {highlightUnderlay}
          {showLineNumbers ? (
            <PromptLineNumbers columnRef={handleLineNumberColumnRef} metrics={lineNumberMetrics} value={value} />
          ) : null}
        </>
      ) : null,
    [handleLineNumberColumnRef, highlightUnderlay, lineNumberMetrics, needsMirror, showLineNumbers, value]
  );

  return (
    <ResizableTextarea
      {...props}
      {...(editsAttention ? PROMPT_ATTENTION_TARGET_PROPS : null)}
      data-prompt-syntax-profile={editsAttention ? syntaxProfile : undefined}
      data-prompt-dynamic={editsAttention && highlightDynamicPrompts ? 'true' : undefined}
      bg={shouldHighlight ? 'transparent' : props.bg}
      caretColor={shouldHighlight ? 'fg' : props.caretColor}
      color={shouldHighlight ? 'transparent' : props.color}
      css={shouldHighlight ? PROMPT_TEXTAREA_HIGHLIGHTED_CSS : props.css}
      fontFamily={fontFamily}
      fontSize={effectiveFontSize}
      lineHeight={effectiveLineHeight}
      overflowWrap="break-word"
      paddingBlock={PROMPT_TEXTAREA_PY}
      paddingInline={PROMPT_TEXTAREA_PX}
      paddingInlineStart={paddingInlineStart}
      textareaRef={handleTextareaRef}
      underlay={underlay}
      value={value}
      onClick={handleClick}
      onMouseDown={handleMouseDown}
      onScroll={handleScroll}
    />
  );
};
