import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';
import type { PromptTemplateRecord } from '@features/generation/data/promptTemplates';
import type { PromptEditor } from '@features/generation/ui/promptFields/promptEditor';
import type { PendingPromptTemplateDraft } from '@features/generation/ui/promptTemplateDraftStore';

import { Popover, Portal, Stack, Text } from '@chakra-ui/react';
import { toPromptTemplateSnapshot } from '@features/generation/data/promptTemplates';
import { useFocusAfterPromptWrite } from '@features/generation/ui/promptFields/promptEditor';
import { PromptTemplateEditor } from '@features/generation/ui/promptFields/PromptTemplateEditor';
import { PromptTemplatesPanel } from '@features/generation/ui/promptFields/PromptTemplatesPanel';
import { useOnPendingPromptTemplateDraft } from '@features/generation/ui/promptTemplateDraftStore';
import { isPromptTemplateMissing, usePromptTemplates } from '@features/generation/ui/usePromptTemplates';
import { IconButton } from '@platform/ui/Button';
import { usePendingDeleteController } from '@platform/ui/list/ListItem';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { PopoverContent } from '@platform/ui/Popover';
import { Tooltip } from '@platform/ui/Tooltip';
import { EyeIcon, LayoutTemplateIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

const POPOVER_POSITIONING_BOTTOM_END = { placement: 'bottom-end' } as const;
const getTemplateKey = (template: PromptTemplateRecord) => template.id;

/**
 * `chosen`: the user applied or cleared a template here. `synced`: an edit in the catalog carried over. `deleted`: the
 * template passed was deleted here, so it stops applying if it still does, decided from what applies now.
 */
export type PromptTemplateChange = 'chosen' | 'synced' | 'deleted';

interface PromptTemplatesButtonProps {
  activeTemplate: PromptTemplateSnapshot | null;
  /** The prompt box shows the applied template's merged prompt, read-only. */
  isViewMode?: boolean;
  /** Where focus goes once the panel hands the prompt back to the user. */
  promptEditor: Pick<PromptEditor, 'element'>;
  showSyntaxHighlighting: boolean;
  /** Whether a template draft handed over from the gallery opens here; it goes to Generate's field, not Upscale's. */
  takesPendingDraft?: boolean;
  onApply: (template: PromptTemplateSnapshot | null, change: PromptTemplateChange) => void;
  /** Bakes the applied template into the prompt. */
  onMerge: () => void;
  /** Absent where the surface has no merged view. */
  onViewModeChange?: (viewMode: boolean) => void;
}

/** A null record creates a template; gallery input may prefill it. */
type EditorTarget = { record: PromptTemplateRecord | null; prefill?: PendingPromptTemplateDraft };

export const PromptTemplatesButton = ({
  activeTemplate,
  isViewMode = false,
  onApply,
  onMerge,
  onViewModeChange,
  promptEditor,
  showSyntaxHighlighting,
  takesPendingDraft = true,
}: PromptTemplatesButtonProps) => {
  const { t } = useTranslation();
  const triggerId = useId();
  const [isOpen, setIsOpen] = useState(false);
  const [editorTarget, setEditorTarget] = useState<EditorTarget | null>(null);
  // Enable the catalog query only for an open panel or applied template; any enabled observer triggers fetching.
  const catalog = usePromptTemplates({ isEnabled: isOpen || activeTemplate !== null });
  // Outlives the panel, so a delete keeps its Undo window through the editor or a close.
  const templateDeletes = usePendingDeleteController({ getKey: getTemplateKey });
  const popoverIds = useMemo(() => ({ trigger: triggerId }), [triggerId]);
  const { finalFocusEl, keepFocusAfterWrite } = useFocusAfterPromptWrite(promptEditor);
  // A draft handed over from the gallery opens the editor straight away.
  useOnPendingPromptTemplateDraft(
    useCallback((prefill: PendingPromptTemplateDraft) => {
      setEditorTarget({ prefill, record: null });
      setIsOpen(true);
    }, []),
    takesPendingDraft
  );

  const handleOpenChange = useCallback((event: { open: boolean }) => {
    setIsOpen(event.open);

    // Reopen at the list rather than resume abandoned drafts.
    if (!event.open) {
      setEditorTarget(null);
    }
  }, []);

  const applyAndClose = useCallback(
    (template: PromptTemplateSnapshot | null) => {
      onApply(template, 'chosen');
      setIsOpen(false);
    },
    [onApply]
  );

  const mergeAndClose = useCallback(() => {
    onMerge();
    keepFocusAfterWrite();
    setIsOpen(false);
  }, [keepFocusAfterWrite, onMerge]);

  /** The panel closes so the prompt box it covers shows the change; going back to editing lands in the prompt. */
  const changeViewModeAndClose = useCallback(
    (viewMode: boolean) => {
      onViewModeChange?.(viewMode);
      if (!viewMode) {
        keepFocusAfterWrite();
      }
      setIsOpen(false);
    },
    [keepFocusAfterWrite, onViewModeChange]
  );

  const detachTemplate = useCallback(
    (template: PromptTemplateRecord) => onApply(toPromptTemplateSnapshot(template), 'deleted'),
    [onApply]
  );

  const startCreate = useCallback(() => setEditorTarget({ record: null }), []);
  const startEdit = useCallback((record: PromptTemplateRecord) => setEditorTarget({ record }), []);
  const closeEditor = useCallback(() => setEditorTarget(null), []);

  /** Refresh the applied snapshot after edits so displayed and generated text agree. */
  const handleSaved = useCallback(
    (saved: PromptTemplateRecord) => {
      if (activeTemplate?.id === saved.id) {
        onApply(toPromptTemplateSnapshot(saved), 'synced');
      }

      setEditorTarget(null);
    },
    [activeTemplate?.id, onApply]
  );

  // Deleted templates still apply their stored snapshot with an explicit notification.
  const isMissing = isPromptTemplateMissing(catalog, activeTemplate);

  const appliedLabel = activeTemplate
    ? t(`widgets.generate.promptTemplates.${isMissing ? 'appliedMissing' : 'applied'}`, { name: activeTemplate.name })
    : null;
  const tooltip = useMemo(
    () =>
      !appliedLabel ? (
        t('widgets.generate.promptTemplates.title')
      ) : isViewMode ? (
        <Stack gap="0">
          <Text>{appliedLabel}</Text>
          <Text color="fg.muted">{t('widgets.generate.promptTemplates.previewing')}</Text>
        </Stack>
      ) : (
        appliedLabel
      ),
    [appliedLabel, isViewMode, t]
  );

  return (
    <Popover.Root
      finalFocusEl={finalFocusEl}
      ids={popoverIds}
      lazyMount
      open={isOpen}
      positioning={POPOVER_POSITIONING_BOTTOM_END}
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      {/* The freshly mounted panel paints one unpositioned frame over this wide trigger; the pointer leave it causes
          would let the tooltip reopen over the open panel, so it stays disabled while the panel is open. */}
      <Tooltip content={tooltip} disabled={isOpen} ids={popoverIds} keepsRootWhenDisabled>
        <Popover.Trigger asChild>
          <IconButton
            aria-label={t('widgets.generate.promptTemplates.title')}
            // The name gives way before the row's other actions; the button's own minimum keeps the icon.
            flexShrink={activeTemplate ? 1 : undefined}
            // Quiet states only: a step back while nothing is applied. No accent, no motion.
            color={activeTemplate ? undefined : 'fg.subtle'}
            px="1"
            size="sm"
            variant="ghost"
            w="auto"
          >
            {/* The eye is the toolbar's only sign that the prompt box is showing the merged prompt. */}
            {isViewMode ? <EyeIcon /> : <LayoutTemplateIcon />}
            {activeTemplate ? (
              <MiddleTruncate
                as="span"
                fontSize="xs"
                maxW="6rem"
                opacity={isMissing ? 0.5 : undefined}
                text={activeTemplate.name}
              />
            ) : (
              <Text as="span" fontSize="xs">
                {t('widgets.generate.templatesButton')}
              </Text>
            )}
          </IconButton>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent w="26rem">
            <Popover.Body p={editorTarget ? '3' : '0'}>
              {editorTarget ? (
                <PromptTemplateEditor
                  // Remount on handover target changes because editor drafts seed only on mount.
                  key={editorTarget.record?.id ?? 'new'}
                  catalog={catalog}
                  prefill={editorTarget.prefill}
                  showSyntaxHighlighting={showSyntaxHighlighting}
                  template={editorTarget.record}
                  onCancel={closeEditor}
                  onSaved={handleSaved}
                />
              ) : (
                <PromptTemplatesPanel
                  activeTemplate={activeTemplate}
                  isActiveTemplateMissing={isMissing}
                  isViewMode={isViewMode}
                  catalog={catalog}
                  deleteController={templateDeletes}
                  onApply={applyAndClose}
                  onDetach={detachTemplate}
                  onCreate={startCreate}
                  onEdit={startEdit}
                  onMerge={mergeAndClose}
                  onViewModeChange={onViewModeChange ? changeViewModeAndClose : undefined}
                />
              )}
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
