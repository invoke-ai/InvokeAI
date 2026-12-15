/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { SystemPromptRecord } from '@features/generation/data/systemPrompts';
import type { SystemPromptCatalog } from '@features/generation/ui/promptFields/useSystemPrompts';
import type { ChangeEvent, Dispatch, SetStateAction } from 'react';

import { createListCollection, HStack, Input, Stack, Text, Textarea } from '@chakra-ui/react';
import {
  parseMaxTokensInput,
  SYSTEM_PROMPT_MAX_TOKENS_DEFAULT,
  SYSTEM_PROMPT_MAX_TOKENS_MAX,
  SYSTEM_PROMPT_MAX_TOKENS_MIN,
} from '@features/generation/core/systemPrompts';
import { PANEL_HEADER_CONTROL_HEIGHT, PromptPanelHeader } from '@features/generation/ui/promptFields/PromptPanelHeader';
// Use subpaths to respect the importer budget.
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import {
  ListItem,
  ListItemUndo,
  type PendingDeleteController,
  usePendingDeleteController,
  usePendingDeletes,
} from '@platform/ui/list/ListItem';
import { ListStack } from '@platform/ui/list/ListStack';
import { Scrollable } from '@platform/ui/Scrollable';
import { Select } from '@platform/ui/Select';
import { Tooltip } from '@platform/ui/Tooltip';
import { CopyIcon, PlusIcon, SettingsIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

interface SystemPromptsFieldProps {
  catalog: SystemPromptCatalog;
  selectedId: string | null;
  /** A state setter: a delete decides from the selection as it is when it commits. */
  onSelect: Dispatch<SetStateAction<string | null>>;
}

/** `record: null` means the editor is composing a new prompt. */
type EditorTarget = { record: SystemPromptRecord | null };

interface Draft {
  name: string;
  content: string;
  /** Raw input text — see `parseMaxTokensInput`. Empty means "use the backend default". */
  maxTokens: string;
}

const EMPTY_DRAFT: Draft = { content: '', maxTokens: '', name: '' };

const getPromptKey = (prompt: SystemPromptRecord) => prompt.id;

/** The manage list; a delete waits out its Undo row whether the list stays open or not. */
const SystemPromptList = ({
  canEdit,
  deleteController,
  prompts,
  selectedId,
  onCommitDelete,
  onDeleteError,
  onDeleteStart,
  onDuplicate,
  onEdit,
  onSelect,
}: {
  canEdit: (prompt: SystemPromptRecord) => boolean;
  deleteController: PendingDeleteController<SystemPromptRecord>;
  prompts: readonly SystemPromptRecord[];
  selectedId: string | null;
  onCommitDelete: (prompt: SystemPromptRecord) => Promise<void>;
  onDeleteError: (error: unknown) => void;
  onDeleteStart: () => void;
  onDuplicate: (prompt: SystemPromptRecord) => void;
  onEdit: (prompt: SystemPromptRecord) => void;
  onSelect: (id: string) => void;
}) => {
  const { t } = useTranslation();
  const deletes = usePendingDeletes(deleteController, { commit: onCommitDelete, onError: onDeleteError });

  return (
    <Scrollable maxH="12rem">
      <ListStack label={t('widgets.generate.systemPrompts.title')}>
        {prompts.map((prompt) => {
          const status = deletes.status(prompt.id);
          const isEditable = canEdit(prompt);

          return status ? (
            <ListItemUndo key={prompt.id} deletes={deletes} density="compact" itemKey={prompt.id} title={prompt.name} />
          ) : (
            <ListItem
              key={prompt.id}
              density="compact"
              // Copying remains available without edit rights over the source.
              extraActions={[
                {
                  icon: CopyIcon,
                  inRow: true,
                  label: t('widgets.generate.systemPrompts.duplicate'),
                  onSelect: () => onDuplicate(prompt),
                  value: 'duplicate',
                },
              ]}
              isActive={prompt.id === selectedId}
              itemKey={prompt.id}
              marksActive
              // Shared by someone else: says why it has no edit controls, without adding colour.
              trailing={isEditable ? undefined : t('widgets.generate.systemPrompts.shared')}
              title={prompt.name}
              onDelete={
                isEditable
                  ? (row) => {
                      onDeleteStart();
                      deletes.remove(prompt, row);
                    }
                  : undefined
              }
              onEdit={isEditable ? () => onEdit(prompt) : undefined}
              onPress={() => onSelect(prompt.id)}
            />
          );
        })}
      </ListStack>
    </Scrollable>
  );
};

export const SystemPromptsField = ({ catalog, onSelect, selectedId }: SystemPromptsFieldProps) => {
  const { canEdit, prompts } = catalog;
  const { t } = useTranslation();
  const selectId = useId();
  const nameFieldId = useId();
  const maxTokensFieldId = useId();
  const [isManaging, setIsManaging] = useState(false);
  const [editorTarget, setEditorTarget] = useState<EditorTarget | null>(null);
  const [draft, setDraft] = useState<Draft>(EMPTY_DRAFT);
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // This field stays mounted while its popover is closed, so a delete keeps its Undo window through Done or a close.
  const promptDeletes = usePendingDeleteController({ getKey: getPromptKey });

  const collection = useMemo(
    () => createListCollection({ items: prompts.map(({ id, name }) => ({ label: name, value: id })) }),
    [prompts]
  );

  const toggleManaging = useCallback(() => {
    setIsManaging((managing) => !managing);
    // Reopening should land on the list, not resume a half-written prompt.
    setEditorTarget(null);
  }, []);

  const startCreate = useCallback(() => {
    setDraft(EMPTY_DRAFT);
    setEditorTarget({ record: null });
  }, []);

  const startEdit = useCallback((record: SystemPromptRecord) => {
    setDraft({
      content: record.content,
      maxTokens: record.maxTokens === null ? '' : String(record.maxTokens),
      name: record.name,
    });
    setEditorTarget({ record });
  }, []);

  const closeEditor = useCallback(() => setEditorTarget(null), []);

  const saveDraft = useCallback(async () => {
    if (!editorTarget || !draft.name.trim() || !draft.content.trim()) {
      return;
    }

    const maxTokens = parseMaxTokensInput(draft.maxTokens);

    // Validate on submit to cover races after the disabled-button render.
    if (maxTokens === 'invalid') {
      setError(
        t('widgets.generate.systemPrompts.maxTokensInvalid', {
          max: SYSTEM_PROMPT_MAX_TOKENS_MAX,
          min: SYSTEM_PROMPT_MAX_TOKENS_MIN,
        })
      );
      return;
    }

    const payload = { content: draft.content, maxTokens, name: draft.name };

    setIsSaving(true);
    setError(null);

    let saved: SystemPromptRecord;

    try {
      saved = editorTarget.record ? await catalog.update(editorTarget.record, payload) : await catalog.create(payload);
    } catch (caught) {
      // Unwrap errors inline; this popover has no toast surface.
      setError(getApiErrorMessage(caught, t('widgets.generate.systemPrompts.couldNotSave')));
      return;
    } finally {
      setIsSaving(false);
    }

    // A newly created prompt becomes the selection — it is almost always why it was written.
    if (!editorTarget.record) {
      onSelect(saved.id);
    }

    setEditorTarget(null);
  }, [catalog, draft, editorTarget, onSelect, t]);

  const duplicatePrompt = useCallback(
    async (prompt: SystemPromptRecord) => {
      setError(null);

      let copy: SystemPromptRecord;

      try {
        copy = await catalog.duplicate(prompt);
      } catch (caught) {
        setError(getApiErrorMessage(caught, t('widgets.generate.systemPrompts.couldNotSave')));
        return;
      }

      // A copy is made to be used or edited, so hand the user straight to it.
      onSelect(copy.id);
      startEdit(copy);
    },
    [catalog, onSelect, startEdit, t]
  );

  const clearError = useCallback(() => setError(null), []);
  const commitDelete = useCallback(
    async (prompt: SystemPromptRecord) => {
      await catalog.remove(prompt);
      // Clear selection to avoid a transient dangling ID even though reads have a fallback.
      onSelect((current) => (current === prompt.id ? null : current));
    },
    [catalog, onSelect]
  );
  // Inline, since this popover has no toast surface.
  const reportDeleteError = useCallback(
    (caught: unknown) => setError(getApiErrorMessage(caught, t('widgets.generate.systemPrompts.couldNotDelete'))),
    [t]
  );

  const handleSave = useCallback(() => void saveDraft(), [saveDraft]);
  const handleDuplicate = useCallback((prompt: SystemPromptRecord) => void duplicatePrompt(prompt), [duplicatePrompt]);
  const handleNameChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => setDraft((current) => ({ ...current, name: event.target.value })),
    []
  );
  const handleContentChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) => setDraft((current) => ({ ...current, content: event.target.value })),
    []
  );
  const handleMaxTokensChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => setDraft((current) => ({ ...current, maxTokens: event.target.value })),
    []
  );
  const handleSelectChange = useCallback(({ value }: { value: string[] }) => onSelect(value[0] ?? null), [onSelect]);

  const isMaxTokensInvalid = parseMaxTokensInput(draft.maxTokens) === 'invalid';
  const maxTokensError = isMaxTokensInvalid
    ? t('widgets.generate.systemPrompts.maxTokensInvalid', {
        max: SYSTEM_PROMPT_MAX_TOKENS_MAX,
        min: SYSTEM_PROMPT_MAX_TOKENS_MIN,
      })
    : null;

  const selectValue = useMemo(() => (selectedId ? [selectedId] : []), [selectedId]);
  // Keep valueText tied to selection because Select renders overrides verbatim.
  const selectedName = useMemo(
    () => (selectedId ? (prompts.find((prompt) => prompt.id === selectedId)?.name ?? null) : null),
    [prompts, selectedId]
  );

  if (isManaging && editorTarget) {
    return (
      <Stack gap="2">
        <PromptPanelHeader
          label={
            editorTarget.record ? t('widgets.generate.systemPrompts.edit') : t('widgets.generate.systemPrompts.new')
          }
          onBack={closeEditor}
        />
        {editorTarget.record?.isPublic ? (
          <Text color="fg.muted" fontSize="xs">
            {t('widgets.generate.systemPrompts.sharedEditWarning')}
          </Text>
        ) : null}
        <Field id={nameFieldId} label={t('widgets.generate.systemPrompts.name')}>
          <Input
            id={nameFieldId}
            placeholder={t('widgets.generate.systemPrompts.namePlaceholder')}
            value={draft.name}
            onChange={handleNameChange}
          />
        </Field>
        <Textarea
          aria-label={t('widgets.generate.systemPrompts.content')}
          minH="6rem"
          placeholder={t('widgets.generate.systemPrompts.contentPlaceholder')}
          value={draft.content}
          onChange={handleContentChange}
        />
        <Field
          error={maxTokensError}
          helpText={t('widgets.generate.systemPrompts.maxTokensHelp', { tokens: SYSTEM_PROMPT_MAX_TOKENS_DEFAULT })}
          id={maxTokensFieldId}
          label={t('widgets.generate.systemPrompts.maxTokens')}
        >
          <Input
            id={maxTokensFieldId}
            // Use inputMode instead of number input so empty-means-default drafts survive.
            inputMode="numeric"
            placeholder={String(SYSTEM_PROMPT_MAX_TOKENS_DEFAULT)}
            value={draft.maxTokens}
            onChange={handleMaxTokensChange}
          />
        </Field>
        {error ? (
          <Text color="fg.error" fontSize="md">
            {error}
          </Text>
        ) : null}
        <HStack justify="flex-end">
          <Button variant="ghost" onClick={closeEditor}>
            {t('common.cancel')}
          </Button>
          <Button
            disabled={!draft.name.trim() || !draft.content.trim() || isMaxTokensInvalid}
            loading={isSaving}
            onClick={handleSave}
          >
            {t('common.save')}
          </Button>
        </HStack>
      </Stack>
    );
  }

  if (isManaging) {
    return (
      <Stack gap="2">
        <PromptPanelHeader label={t('widgets.generate.systemPrompts.title')}>
          <Button h={PANEL_HEADER_CONTROL_HEIGHT} size="sm" variant="ghost" onClick={startCreate}>
            <PlusIcon />
            {t('widgets.generate.systemPrompts.new')}
          </Button>
        </PromptPanelHeader>
        {prompts.length === 0 ? (
          <Text color="fg.subtle" fontSize="md">
            {t('widgets.generate.systemPrompts.none')}
          </Text>
        ) : (
          <SystemPromptList
            canEdit={canEdit}
            deleteController={promptDeletes}
            prompts={prompts}
            selectedId={selectedId}
            onCommitDelete={commitDelete}
            onDeleteError={reportDeleteError}
            onDeleteStart={clearError}
            onDuplicate={handleDuplicate}
            onEdit={startEdit}
            onSelect={onSelect}
          />
        )}
        {error ? (
          <Text color="fg.error" fontSize="md" role="alert">
            {error}
          </Text>
        ) : null}
        <Button variant="ghost" onClick={toggleManaging}>
          {t('common.done')}
        </Button>
      </Stack>
    );
  }

  return (
    <Field id={selectId} label={t('widgets.generate.systemPrompts.title')}>
      <HStack gap="1">
        <Select
          aria-label={t('widgets.generate.systemPrompts.title')}
          collection={collection}
          disabled={prompts.length === 0}
          flex="1"
          id={selectId}
          value={selectValue}
          valueText={selectedName ?? t('widgets.generate.systemPrompts.none')}
          onValueChange={handleSelectChange}
        />
        <Tooltip content={t('widgets.generate.systemPrompts.manage')}>
          <IconButton
            aria-label={t('widgets.generate.systemPrompts.manage')}
            size="sm"
            variant="ghost"
            onClick={toggleManaging}
          >
            <SettingsIcon />
          </IconButton>
        </Tooltip>
      </HStack>
      {/* A delete that failed after Done closed the list reports here. */}
      {error ? (
        <Text color="fg.error" fontSize="md" role="alert">
          {error}
        </Text>
      ) : null}
    </Field>
  );
};
