import type { PromptHistoryItem } from '@features/generation/contracts';
import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';
import type { ExpandPromptSuggestion, GenerateLora, GenerateModelConfig } from '@features/generation/core/types';
import type { ChangeEvent, KeyboardEvent } from 'react';

import { Box, Text } from '@chakra-ui/react';
import { supportsPromptAttentionSyntax } from '@features/generation/core/prompt/compel';
import { getLoraTriggerPhrases } from '@features/generation/core/prompt/highlight';
import { getEffectivePositivePrompt, getPositivePromptTemplateChunks } from '@features/generation/core/promptTemplates';
import { isLoraCompatibleWithModel, syncGenerateLorasWithModels } from '@features/generation/core/settings';
import { useRegisterGenerateDraftFlusher } from '@features/generation/ui/generateDraftRegistry';
import { useGenerationUi } from '@features/generation/ui/GenerationUiContext';
import { useDebouncedDraftValue } from '@features/generation/ui/useDebouncedDraftValue';
import { useDynamicPrompts } from '@features/generation/ui/useDynamicPrompts';
import { useWildcards } from '@features/generation/ui/useWildcards';
import { DropZone, Field } from '@platform/ui';
import { useCallback, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import type { DynamicPromptsFieldConfig } from './DynamicPromptsPanel';
import type { PromptEditor } from './promptEditor';
import type { PromptTemplateChange } from './PromptTemplatesButton';

import { DynamicPromptsNotice } from './DynamicPromptsNotice';
import {
  PositivePromptActions,
  PromptTriggerPopover,
  type PromptTemplateState,
  type SavedPromptModels,
} from './PositivePromptActions';
import {
  editTextareaText,
  insertPromptText,
  type PositivePromptOwner,
  registerPositivePromptElement,
} from './promptFocus';
import { promptHistoryNavigation } from './promptHistoryNavigation';
import { PromptTextarea } from './PromptTextarea';
import { usePromptImageDrop } from './usePromptImageDrop';
import { usePromptTriggerAutocomplete } from './usePromptTriggerAutocomplete';
import { usePromptTriggerPicker } from './usePromptTriggerPicker';

const PROMPT_INPUT_DEBOUNCE_MS = 250;

interface PositivePromptFieldProps {
  batchCount?: number;
  /** Absent on surfaces whose prompt is not batch-expanded. */
  dynamicPrompts?: DynamicPromptsFieldConfig | null;
  /** Absent on surfaces whose model family has no prompt enhancer of its own. */
  expandPromptSuggestion?: ExpandPromptSuggestion | null;
  /** Whose prompt focus requests reach this field. */
  focusOwner?: PositivePromptOwner;
  /** Absent on surfaces with no template concept (Video). */
  promptTemplate?: PromptTemplateSnapshot | null;
  /**
   * Whether a template draft handed over from the gallery opens in this field's templates. The handover reveals
   * Generate, so Upscale, which shares Generate's template, leaves it to Generate's field.
   */
  takesPendingTemplateDraft?: boolean;
  /** Show the merged prompt read-only instead of the authored text. */
  isTemplateViewMode?: boolean;
  onTemplateViewModeChange?: (viewMode: boolean) => void;
  heightPx: number;
  loras: GenerateLora[];
  projectId: string;
  selectedModel: GenerateModelConfig | undefined;
  showSyntaxHighlighting: boolean;
  value: string;
  onChange: (value: string) => void;
  /** Replace the prompt and remove its template atomically; omit this action on non-template surfaces. */
  onFlattenPromptTemplate?: (prompt: string) => void;
  /** Apply or clear the active template. Absent on surfaces with no templates. */
  onApplyPromptTemplate?: (template: PromptTemplateSnapshot | null, change: PromptTemplateChange) => void;
  onResizeEnd: (heightPx: number) => void;
  onUsePrompt: (prompt: PromptHistoryItem) => void;
  /** Where Expand and Image to Prompt save their model picks; absent keeps them for the session. */
  savedPromptModels?: SavedPromptModels;
}

/** The positive prompt is the only field whose `__name__` references resolve. */
const POSITIVE_PROMPT_TRIGGER_KEYS = ['<', '_'] as const;

export const PositivePromptField = ({
  batchCount = 1,
  dynamicPrompts = null,
  expandPromptSuggestion = null,
  focusOwner = 'generate',
  heightPx,
  isTemplateViewMode = false,
  loras,
  onApplyPromptTemplate,
  onChange,
  onFlattenPromptTemplate,
  onResizeEnd,
  onTemplateViewModeChange,
  onUsePrompt,
  projectId,
  promptTemplate = null,
  savedPromptModels,
  selectedModel,
  showSyntaxHighlighting,
  takesPendingTemplateDraft = true,
  value,
}: PositivePromptFieldProps) => {
  const { t } = useTranslation();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const { knownNames: knownWildcards } = useWildcards();
  const readsAttentionSyntax = supportsPromptAttentionSyntax(selectedModel?.base);
  const { catalog, status: catalogStatus } = useGenerationUi().models;
  // Colour only what the concept rows show as running, with the catalog's current phrases.
  const loraTriggers = useMemo(() => {
    const installedKeys = new Set(catalog.map((model) => model.key));

    return getLoraTriggerPhrases(syncGenerateLorasWithModels(loras, catalog), (lora) =>
      lora.isEnabled &&
      (catalogStatus !== 'loaded' || installedKeys.has(lora.model.key)) &&
      selectedModel &&
      isLoraCompatibleWithModel(lora.model, selectedModel)
        ? lora.model.trigger_phrases
        : null
    );
  }, [catalog, catalogStatus, loras, selectedModel]);
  const { commitDraftValue, draftValue, flushDraftValue, readDraftValue, setDraftValue } = useDebouncedDraftValue({
    delayMs: PROMPT_INPUT_DEBOUNCE_MS,
    onCommit: onChange,
    resetKey: projectId,
    value,
  });

  useRegisterGenerateDraftFlusher(flushDraftValue);

  const commitPromptChange = useCallback(
    (nextValue: string) => {
      promptHistoryNavigation.reset();
      setDraftValue(nextValue);
    },
    [setDraftValue]
  );

  /**
   * Programmatic rewrites (Expand, Image to Prompt, history, dynamic prompt picks) go through the browser's editing so
   * Ctrl+Z restores what was there; where that cannot happen (see `editTextareaText`) the value is written directly.
   */
  const writePrompt = useCallback(
    (nextValue: string, { withoutFocus = false }: { withoutFocus?: boolean } = {}) => {
      flushDraftValue();
      promptHistoryNavigation.reset();

      if (!withoutFocus && editTextareaText(textareaRef.current, nextValue)) {
        flushDraftValue();
      } else {
        commitDraftValue(nextValue);
      }
    },
    [commitDraftValue, flushDraftValue]
  );
  // Read by late results and Undo closures, which outlive the render that made them.
  const projectIdRef = useRef(projectId);
  // eslint-disable-next-line react/refs
  projectIdRef.current = projectId;
  const promptEditor = useMemo(
    (): PromptEditor => ({
      element: () => textareaRef.current,
      isShowing: (id) => textareaRef.current?.isConnected === true && projectIdRef.current === id,
      read: readDraftValue,
      write: writePrompt,
    }),
    [readDraftValue, writePrompt]
  );

  // Preserve textarea identity for sizing/hotkeys; only an actual template makes it read-only.
  const isViewingMerged = isTemplateViewMode && promptTemplate !== null;

  // Disable drops while merged view hides authored text. Destructure the ref to keep compiler analysis safe.
  const {
    droppedImage,
    isDragActive: isImageDragActive,
    isOver: isImageDropOver,
    setNodeRef: setImageDropRef,
  } = usePromptImageDrop({ disabled: isViewingMerged });

  const autocomplete = usePromptTriggerAutocomplete({
    isDisabled: isViewingMerged,
    keys: POSITIVE_PROMPT_TRIGGER_KEYS,
    loras,
    onChange: commitPromptChange,
    selectedModel,
  });

  // Inserts read the draft as of the latest edit, so the actions row holds its memo between keystrokes.
  const insertTextAtCaret = useCallback(
    (text: string) => {
      insertPromptText({ onChange: commitPromptChange, textarea: textareaRef.current, text, value: readDraftValue() });
    },
    [commitPromptChange, readDraftValue]
  );
  const triggerPicker = usePromptTriggerPicker({ insert: insertTextAtCaret });

  const handlePromptKeyDown = useCallback(
    (event: KeyboardEvent<HTMLTextAreaElement>) => {
      if (event.altKey || event.ctrlKey || event.metaKey) {
        return;
      }

      autocomplete.handleKeyDown(event);
    },
    [autocomplete]
  );

  // The surface applies the whole entry (negative prompt included) from settings that hold the latest typing; the
  // positive prompt then lands as an edit of its own.
  const handleUsePrompt = useCallback(
    (prompt: PromptHistoryItem) => {
      flushDraftValue();
      onUsePrompt(prompt);
      writePrompt(prompt.positivePrompt);
    },
    [flushDraftValue, onUsePrompt, writePrompt]
  );

  const handleTextareaRef = useCallback(
    (element: HTMLTextAreaElement | null) => {
      registerPositivePromptElement(focusOwner, element, textareaRef.current);
      textareaRef.current = element;
    },
    [focusOwner]
  );

  // Merge against the live draft so expansion counts do not lag behind debounce.
  const effectivePositivePrompt = useMemo(
    () => getEffectivePositivePrompt(draftValue, promptTemplate),
    [draftValue, promptTemplate]
  );

  const flattenPromptTemplate = useCallback(
    (prompt: string) => {
      flushDraftValue();
      onFlattenPromptTemplate?.(prompt);
      writePrompt(prompt);
    },
    [flushDraftValue, onFlattenPromptTemplate, writePrompt]
  );
  const mergePromptTemplate = useCallback(
    () => flattenPromptTemplate(getEffectivePositivePrompt(readDraftValue(), promptTemplate)),
    [flattenPromptTemplate, promptTemplate, readDraftValue]
  );
  const expansion = useDynamicPrompts(effectivePositivePrompt, dynamicPrompts);

  const templateState = useMemo(
    (): PromptTemplateState => ({
      active: promptTemplate,
      isViewMode: isViewingMerged,
      onApply: onApplyPromptTemplate,
      onFlatten: flattenPromptTemplate,
      onMerge: mergePromptTemplate,
      onViewModeChange: onTemplateViewModeChange,
      takesPendingDraft: takesPendingTemplateDraft,
    }),
    [
      flattenPromptTemplate,
      isViewingMerged,
      mergePromptTemplate,
      onApplyPromptTemplate,
      onTemplateViewModeChange,
      promptTemplate,
      takesPendingTemplateDraft,
    ]
  );

  const hasPositivePrompt = draftValue.trim() !== '';
  const { isOpen: isTriggerPickerOpen, open: openTriggerPicker } = triggerPicker;
  const labelEnd = useMemo(
    () => (
      <PositivePromptActions
        attentionSyntax={readsAttentionSyntax}
        batchCount={batchCount}
        droppedImage={droppedImage}
        dynamicPrompts={dynamicPrompts}
        expandPromptSuggestion={expandPromptSuggestion}
        expansion={expansion}
        hasPositivePrompt={hasPositivePrompt}
        isPromptTriggerPickerOpen={isTriggerPickerOpen}
        showSyntaxHighlighting={showSyntaxHighlighting}
        onInsertText={insertTextAtCaret}
        loras={loras}
        promptEditor={promptEditor}
        template={templateState}
        projectId={projectId}
        savedPromptModels={savedPromptModels}
        selectedModel={selectedModel}
        onOpenPromptTriggerPicker={openTriggerPicker}
        onUsePrompt={handleUsePrompt}
      />
    ),
    [
      batchCount,
      dynamicPrompts,
      expandPromptSuggestion,
      expansion,
      handleUsePrompt,
      hasPositivePrompt,
      droppedImage,
      insertTextAtCaret,
      isTriggerPickerOpen,
      loras,
      openTriggerPicker,
      projectId,
      promptEditor,
      readsAttentionSyntax,
      savedPromptModels,
      selectedModel,
      showSyntaxHighlighting,
      templateState,
    ]
  );

  const handlePromptChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) => {
      commitPromptChange(event.currentTarget.value);
      autocomplete.refresh(event.currentTarget);
    },
    [autocomplete, commitPromptChange]
  );

  /** Clicking moves the caret, which may land in — or out of — a trigger. */
  const handlePromptClick = useCallback(() => autocomplete.refresh(textareaRef.current), [autocomplete]);

  const templateChunks = useMemo(
    () => (isViewingMerged ? getPositivePromptTemplateChunks(draftValue, promptTemplate) : null),
    [draftValue, isViewingMerged, promptTemplate]
  );

  const exitViewMode = useCallback(() => onTemplateViewModeChange?.(false), [onTemplateViewModeChange]);

  return (
    <Field hint="positivePrompt" label={t('common.prompt')} labelEnd={labelEnd}>
      <Box ref={setImageDropRef} position="relative">
        <PromptTextarea
          {...autocomplete.comboboxProps}
          aria-label={t('widgets.generate.positivePrompt')}
          attentionSyntax={readsAttentionSyntax ? 'edit' : 'none'}
          defaultHeightPx={heightPx}
          minHeightPx={96}
          resizeHandleAriaLabel={t('widgets.generate.resizePositivePrompt')}
          fontFamily="mono"
          highlightDynamicPrompts={dynamicPrompts?.enabled === true}
          knownWildcards={knownWildcards}
          loraTriggers={loraTriggers}
          readOnly={isViewingMerged}
          showSyntaxHighlighting={showSyntaxHighlighting}
          templateChunks={templateChunks}
          textareaRef={handleTextareaRef}
          title={isViewingMerged ? t('widgets.generate.promptTemplates.editAuthored') : undefined}
          value={isViewingMerged ? effectivePositivePrompt : draftValue}
          onBlur={autocomplete.close}
          onChange={handlePromptChange}
          onClick={handlePromptClick}
          onExitMergedView={exitViewMode}
          onKeyDown={handlePromptKeyDown}
          onResizeEnd={onResizeEnd}
        />
        {/* Keep pointer events off; dnd-kit targets the wrapper. */}
        {isImageDragActive ? (
          <DropZone
            alignItems="center"
            display="flex"
            inset="0"
            isOver={isImageDropOver}
            justifyContent="center"
            pointerEvents="none"
            position="absolute"
            variant="overlay"
            zIndex="2"
          >
            <Text color="fg" fontSize="lg" fontWeight="700" textAlign="center">
              {t('widgets.generate.dropImageToPrompt')}
            </Text>
          </DropZone>
        ) : null}
      </Box>
      {dynamicPrompts ? (
        <DynamicPromptsNotice config={dynamicPrompts} expansion={expansion} prompt={effectivePositivePrompt} />
      ) : null}
      {autocomplete.element}
      {triggerPicker.dismissElement}
      {triggerPicker.isOpen ? (
        <PromptTriggerPopover
          loras={loras}
          open
          positioning={triggerPicker.positioning}
          selectedModel={selectedModel}
          onClose={triggerPicker.close}
          onSelect={triggerPicker.select}
        />
      ) : null}
    </Field>
  );
};
