import type { PromptAstNode, PromptRange, PromptToken } from './ast';

import { parsePromptTokens, tokenizePrompt } from './ast';
import { scanDynamicPromptSyntax } from './dynamicPromptSyntax';

export interface LoraTriggerPhrase {
  /** The LoRA's place in the concept list, so the prompt and the concept rows agree on its colour without storing one. */
  colorIndex: number;
  phrase: string;
}

/** Trimmed, non-empty and distinct, as both the prompt highlight and the concept rows show them. */
export const normalizeTriggerPhrases = (phrases: readonly string[] | null | undefined): string[] => [
  ...new Set((phrases ?? []).map((phrase) => phrase.trim()).filter(Boolean)),
];

/**
 * Each active LoRA's trigger phrases, longest first so a phrase wins over a shorter one starting at the same place.
 * `activePhrases` returns a LoRA's phrases, or nothing when the LoRA will not run.
 */
export const getLoraTriggerPhrases = <T>(
  loras: readonly T[],
  activePhrases: (lora: T) => readonly string[] | null | undefined
): LoraTriggerPhrase[] =>
  loras
    .flatMap((lora, index) =>
      normalizeTriggerPhrases(activePhrases(lora)).map((phrase) => ({ colorIndex: index, phrase }))
    )
    .sort((left, right) => right.phrase.length - left.phrase.length);

const escapeRegExp = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// The prompt tokenizer's word characters, so a match always covers whole tokens.
const WORD_CHAR = '[\\p{L}\\p{M}\\p{N}_]';

/** Case-insensitive whole-word matches: `cat` matches in `a cat,` but not in `catgirl`. */
export const findTriggerPhrase = (prompt: string, phrase: string): PromptRange[] => {
  const pattern = new RegExp(`(?<!${WORD_CHAR})${escapeRegExp(phrase)}(?!${WORD_CHAR})`, 'giu');

  return [...prompt.matchAll(pattern)].map((match) => ({ start: match.index, end: match.index + match[0].length }));
};

export type PromptHighlightKind =
  | 'text'
  | 'attention'
  | 'attentionNumeric'
  | 'group'
  | 'embedding'
  | 'loraTrigger'
  | 'escapedParen'
  | 'promptFunctionMethod'
  | 'promptFunctionArg'
  | 'punctuation'
  | 'variantBrace'
  | 'variantSeparator'
  | 'variantWeight'
  | 'variantRange'
  | 'variantSampler'
  | 'wildcard'
  | 'promptVariable'
  | 'promptVariableOperator'
  | 'comment'
  | 'error';

export interface PromptHighlightOptions {
  /**
   * False when the model reads the prompt as plain text: Compel's weights, groups, embeddings, functions and bracket
   * errors stay plain. Dynamic-prompt syntax is expanded before any encoder sees the prompt, so it is unaffected.
   */
  attentionSyntax?: boolean;
  /** Enable dynamic highlighting only on surfaces that actually expand syntax. */
  dynamicPrompts?: boolean;
  /** Resolvable wildcard names; omitted leaves every `__name__` neutral. */
  knownWildcards?: ReadonlySet<string>;
  /** Enabled LoRAs' trigger phrases, each coloured as its LoRA. */
  loraTriggers?: readonly LoraTriggerPhrase[];
}

export interface PromptHighlightSegment {
  /** Set on `loraTrigger` segments. */
  colorIndex?: number;
  kind: PromptHighlightKind;
  range: PromptRange;
  text: string;
}

interface HighlightAnnotation {
  colorIndex?: number;
  kind: PromptHighlightKind;
  priority: number;
  range: PromptRange;
}

const ANNOTATION_PRIORITY = {
  // Comments outrank syntax errors because stripping precedes parsing.
  comment: 110,
  error: 100,
  promptVariableOperator: 46,
  wildcard: 45,
  promptVariable: 45,
  variantRange: 42,
  variantSampler: 42,
  variantWeight: 42,
  variantBrace: 41,
  variantSeparator: 41,
  embedding: 40,
  promptFunctionMethod: 35,
  // Above plain words and brackets, below any syntax that changes what the words mean.
  loraTrigger: 25,
  promptFunctionArg: 5,
} as const;

const BASE_PRIORITY: Record<PromptHighlightKind, number> = {
  attention: 30,
  attentionNumeric: 30,
  comment: 110,
  embedding: 30,
  error: 100,
  escapedParen: 20,
  group: 20,
  loraTrigger: 25,
  promptFunctionArg: 5,
  promptFunctionMethod: 35,
  promptVariable: 45,
  promptVariableOperator: 46,
  punctuation: 10,
  text: 0,
  variantBrace: 41,
  variantRange: 42,
  variantSampler: 42,
  variantSeparator: 41,
  variantWeight: 42,
  wildcard: 45,
};

const isNumericAttention = (value: unknown): boolean => typeof value === 'number' || !Number.isNaN(Number(value));

const tokenKind = (token: PromptToken): PromptHighlightKind => {
  switch (token.type) {
    case 'weight':
      return isNumericAttention(token.value) ? 'attentionNumeric' : 'attention';
    case 'lparen':
    case 'rparen':
      return 'group';
    case 'lembed':
    case 'rembed':
      return 'embedding';
    case 'escaped_paren':
      return 'escapedParen';
    case 'punct':
      return 'punctuation';
    default:
      return 'text';
  }
};

const covers = (outer: PromptRange, inner: PromptRange): boolean =>
  outer.start <= inner.start && outer.end >= inner.end;

/** Sweep in order and drop expired annotations to avoid rescanning them for every token. */
const forEachTokenAnnotation = (
  tokens: readonly PromptToken[],
  annotations: readonly HighlightAnnotation[],
  visit: (token: PromptToken, annotation: HighlightAnnotation | undefined) => void
): void => {
  // Break ties by collection order.
  const ordered = annotations
    .map((annotation, index) => ({ annotation, index }))
    .sort((left, right) => left.annotation.range.start - right.annotation.range.start || left.index - right.index);
  const active: { annotation: HighlightAnnotation; index: number }[] = [];
  let next = 0;

  for (const token of tokens) {
    while (next < ordered.length && (ordered[next]?.annotation.range.start ?? Infinity) <= token.range.start) {
      const entry = ordered[next];

      if (entry) {
        active.push(entry);
      }

      next++;
    }

    let kept = 0;

    for (const entry of active) {
      if (entry.annotation.range.end >= token.range.end) {
        active[kept] = entry;
        kept++;
      }
    }

    active.length = kept;

    let best: { annotation: HighlightAnnotation; index: number } | undefined;

    for (const entry of active) {
      if (!covers(entry.annotation.range, token.range)) {
        continue;
      }

      if (!best || entry.annotation.priority > best.annotation.priority) {
        best = entry;
      }
    }

    visit(token, best?.annotation);
  }
};

const addPromptFunctionAnnotations = (
  prompt: string,
  node: Extract<PromptAstNode, { type: 'prompt_function' }>,
  annotations: HighlightAnnotation[]
): void => {
  for (const arg of node.promptArgs) {
    annotations.push({
      kind: 'promptFunctionArg',
      priority: ANNOTATION_PRIORITY.promptFunctionArg,
      range: arg.contentRange,
    });
  }

  const lastArg = node.promptArgs.at(-1);
  const methodStart = lastArg ? prompt.indexOf('.', lastArg.contentRange.end) : -1;

  if (methodStart >= 0 && methodStart < node.range.end) {
    annotations.push({
      kind: 'promptFunctionMethod',
      priority: ANNOTATION_PRIORITY.promptFunctionMethod,
      range: { start: methodStart, end: node.range.end },
    });
  }
};

const collectAnnotations = (
  prompt: string,
  nodes: PromptAstNode[],
  annotations: HighlightAnnotation[] = []
): HighlightAnnotation[] => {
  for (const node of nodes) {
    if (node.type === 'embedding') {
      annotations.push({ kind: 'embedding', priority: ANNOTATION_PRIORITY.embedding, range: node.range });
      continue;
    }

    if (node.type === 'group') {
      collectAnnotations(prompt, node.children, annotations);
      continue;
    }

    if (node.type === 'prompt_function') {
      addPromptFunctionAnnotations(prompt, node, annotations);
      collectAnnotations(
        prompt,
        node.promptArgs.flatMap((arg) => arg.nodes),
        annotations
      );
    }
  }

  return annotations;
};

const collectParenthesisErrors = (tokens: PromptToken[]): HighlightAnnotation[] => {
  const annotations: HighlightAnnotation[] = [];
  const stack: PromptToken[] = [];

  for (const token of tokens) {
    if (token.type === 'lparen') {
      stack.push(token);
    } else if (token.type === 'rparen') {
      if (stack.length > 0) {
        stack.pop();
      } else {
        annotations.push({ kind: 'error', priority: ANNOTATION_PRIORITY.error, range: token.range });
      }
    }
  }

  for (const token of stack) {
    annotations.push({ kind: 'error', priority: ANNOTATION_PRIORITY.error, range: token.range });
  }

  return annotations;
};

const appendSegment = (segments: PromptHighlightSegment[], segment: PromptHighlightSegment): void => {
  const previous = segments.at(-1);

  if (
    previous &&
    previous.kind === segment.kind &&
    previous.colorIndex === segment.colorIndex &&
    previous.range.end === segment.range.start
  ) {
    previous.text += segment.text;
    previous.range.end = segment.range.end;
    return;
  }

  segments.push(segment);
};

const collectDynamicPromptAnnotations = (prompt: string, knownWildcards?: ReadonlySet<string>): HighlightAnnotation[] =>
  scanDynamicPromptSyntax(prompt, knownWildcards).map(({ kind, range }) => ({
    kind,
    priority: ANNOTATION_PRIORITY[kind],
    range,
  }));

const collectLoraTriggerAnnotations = (prompt: string, triggers: readonly LoraTriggerPhrase[]): HighlightAnnotation[] =>
  triggers.flatMap(({ colorIndex, phrase }) =>
    findTriggerPhrase(prompt, phrase).map((range) => ({
      colorIndex,
      kind: 'loraTrigger' as const,
      priority: ANNOTATION_PRIORITY.loraTrigger,
      range,
    }))
  );

export const buildPromptHighlightSegments = (
  prompt: string,
  options: PromptHighlightOptions = {}
): PromptHighlightSegment[] => {
  if (!prompt) {
    return [];
  }

  try {
    const attentionSyntax = options.attentionSyntax ?? true;
    // Compel tokens still segment the prompt, so dynamic annotations land on the same boundaries either way.
    const tokens = tokenizePrompt(prompt);
    const annotations = [
      ...(attentionSyntax
        ? [...collectAnnotations(prompt, parsePromptTokens(tokens)), ...collectParenthesisErrors(tokens)]
        : []),
      ...(options.dynamicPrompts ? collectDynamicPromptAnnotations(prompt, options.knownWildcards) : []),
      ...(options.loraTriggers ? collectLoraTriggerAnnotations(prompt, options.loraTriggers) : []),
    ];
    const segments: PromptHighlightSegment[] = [];

    forEachTokenAnnotation(tokens, annotations, (token, annotation) => {
      const baseKind = attentionSyntax ? tokenKind(token) : 'text';
      const winner = annotation && annotation.priority > BASE_PRIORITY[baseKind] ? annotation : undefined;

      appendSegment(segments, {
        ...(winner?.colorIndex === undefined ? {} : { colorIndex: winner.colorIndex }),
        kind: winner?.kind ?? baseKind,
        range: { ...token.range },
        text: prompt.slice(token.range.start, token.range.end),
      });
    });

    return segments;
  } catch {
    return [{ kind: 'text', range: { start: 0, end: prompt.length }, text: prompt }];
  }
};
