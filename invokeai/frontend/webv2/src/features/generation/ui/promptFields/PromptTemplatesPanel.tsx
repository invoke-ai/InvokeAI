import type { PromptTemplateSnapshot } from '@features/generation/core/promptTemplates';
import type { PromptTemplateRecord } from '@features/generation/data/promptTemplates';
import type { PromptTemplateCatalog } from '@features/generation/ui/usePromptTemplates';
import type { ChangeEvent } from 'react';

import { Box, HStack, Icon, Input, Stack, Text } from '@chakra-ui/react';
import { searchCatalog } from '@features/generation/core/catalogSearch';
import { PROMPT_TEMPLATE_PLACEHOLDER } from '@features/generation/core/promptTemplates';
import { toPromptTemplateSnapshot } from '@features/generation/data/promptTemplates';
import { useGenerationUi } from '@features/generation/ui/GenerationUiContext';
import { PromptTemplateImage } from '@features/generation/ui/promptFields/PromptTemplateImage';
import { downloadBlob } from '@platform/browser/downloadBlob';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton, INSET_BUTTON_PROPS } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { LoadError } from '@platform/ui/LoadError';
import { PopoverListFooter, PopoverListHeader, PopoverListSearch, PopoverListTitle } from '@platform/ui/Popover';
import { Row } from '@platform/ui/Row';
import { Scrollable } from '@platform/ui/Scrollable';
import { Tooltip } from '@platform/ui/Tooltip';
import {
  CheckIcon,
  DownloadIcon,
  EyeIcon,
  ImageIcon,
  MergeIcon,
  PencilIcon,
  PlusIcon,
  TrashIcon,
  UploadIcon,
  XIcon,
} from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

const THUMBNAIL_SIZE = '7';
const LIST_CONTENT_PROPS = { p: '1' } as const;
// Use a distinct hover fill on bg.muted surfaces.
const TEMPLATE_ROW_HOVER_PROPS = { bg: 'bg.hover' };
const TEMPLATE_THUMBNAIL_FALLBACK = (
  <Box
    alignItems="center"
    bg="bg.emphasized"
    boxSize={THUMBNAIL_SIZE}
    color="fg.subtle"
    display="flex"
    flexShrink="0"
    justifyContent="center"
    rounded="sm"
  >
    <ImageIcon size={12} />
  </Box>
);

interface PromptTemplatesPanelProps {
  catalog: PromptTemplateCatalog;
  activeTemplate: PromptTemplateSnapshot | null;
  /** The applied template is no longer in the catalog — deleted elsewhere. */
  isActiveTemplateMissing: boolean;
  isViewMode?: boolean;
  onApply: (template: PromptTemplateSnapshot | null) => void;
  onMerge: () => void;
  onViewModeChange?: (viewMode: boolean) => void;
  /** Detach a deleted active template without closing the manager. */
  onDetach: () => void;
  onEdit: (template: PromptTemplateRecord) => void;
  onCreate: () => void;
}

const getTemplateProse = (template: PromptTemplateRecord): readonly string[] => [
  template.positivePrompt,
  template.negativePrompt,
];

export const PromptTemplatesPanel = ({
  activeTemplate,
  catalog,
  isActiveTemplateMissing,
  isViewMode = false,
  onApply,
  onDetach,
  onCreate,
  onEdit,
  onMerge,
  onViewModeChange,
}: PromptTemplatesPanelProps) => {
  const { t } = useTranslation();
  const { capabilities, notifications } = useGenerationUi();
  const canManagePromptTemplates = capabilities.canManagePromptTemplates;
  const [searchTerm, setSearchTerm] = useState('');
  const [pendingDelete, setPendingDelete] = useState<PromptTemplateRecord | null>(null);

  const personalTemplates = useMemo(
    () => searchCatalog(catalog.personalTemplates, searchTerm, getTemplateProse),
    [catalog.personalTemplates, searchTerm]
  );
  const sharedTemplates = useMemo(
    () => searchCatalog(catalog.sharedTemplates, searchTerm, getTemplateProse),
    [catalog.sharedTemplates, searchTerm]
  );
  const defaultTemplates = useMemo(
    () => searchCatalog(catalog.defaultTemplates, searchTerm, getTemplateProse),
    [catalog.defaultTemplates, searchTerm]
  );
  const hasResults = personalTemplates.length > 0 || sharedTemplates.length > 0 || defaultTemplates.length > 0;

  const handleSearchChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => setSearchTerm(event.currentTarget.value),
    []
  );

  const clearActiveTemplate = useCallback(() => onApply(null), [onApply]);
  const closeDeleteDialog = useCallback(() => setPendingDelete(null), []);

  /** Report errors through notifications because confirmation closes on failure. */
  const confirmDelete = useCallback(async () => {
    if (!pendingDelete) {
      return;
    }

    try {
      await catalog.remove(pendingDelete);

      if (activeTemplate?.id === pendingDelete.id) {
        onDetach();
      }
    } catch (caught) {
      notifications.reportError({
        area: 'delete-prompt-template',
        message: getApiErrorMessage(caught, t('widgets.generate.promptTemplates.couldNotDelete')),
        namespace: 'generation',
      });
    }
  }, [activeTemplate, catalog, notifications, onDetach, pendingDelete, t]);

  return (
    <Stack gap="0">
      <PopoverListHeader>
        <PopoverListTitle label={t('widgets.generate.promptTemplates.title')}>
          <Button size="sm" variant="ghost" onClick={onCreate}>
            <PlusIcon />
            {t('widgets.generate.promptTemplates.newTemplate')}
          </Button>
        </PopoverListTitle>
        <PopoverListSearch>
          {activeTemplate ? (
            <AppliedTemplate
              isMissing={isActiveTemplateMissing}
              isViewMode={isViewMode}
              name={activeTemplate.name}
              onClear={clearActiveTemplate}
              onMerge={onMerge}
              onViewModeChange={onViewModeChange}
            />
          ) : null}

          <Input
            aria-label={t('widgets.generate.promptTemplates.search')}
            placeholder={t('widgets.generate.promptTemplates.search')}
            value={searchTerm}
            onChange={handleSearchChange}
          />

          {/* A failed refresh keeps the templates read before; only a failure with nothing to show fills the list. */}
          {catalog.isError && catalog.templates.length > 0 ? (
            <LoadError
              detail={catalog.errorDetail}
              isRetrying={catalog.isRetrying}
              layout="inline"
              message={t('widgets.generate.promptTemplates.couldNotRefresh')}
              onRetry={catalog.retry}
            />
          ) : null}
        </PopoverListSearch>
      </PopoverListHeader>

      <Scrollable contentProps={LIST_CONTENT_PROPS} h="16rem" label={t('widgets.generate.promptTemplates.title')}>
        {catalog.isLoading ? (
          <PanelMessage>{t('widgets.generate.promptTemplates.loading')}</PanelMessage>
        ) : catalog.isError && catalog.templates.length === 0 ? (
          <LoadError
            detail={catalog.errorDetail}
            isRetrying={catalog.isRetrying}
            layout="state"
            message={t('widgets.generate.promptTemplates.couldNotLoad')}
            onRetry={catalog.retry}
          />
        ) : !hasResults ? (
          <PanelMessage>
            {searchTerm.trim()
              ? t('widgets.generate.promptTemplates.noMatches')
              : t('widgets.generate.promptTemplates.noTemplatesYet')}
          </PanelMessage>
        ) : (
          <Stack gap="2">
            <TemplateGroup
              activeTemplateId={activeTemplate?.id ?? null}
              label={t('widgets.generate.promptTemplates.yourTemplates')}
              templates={personalTemplates}
              onApply={onApply}
              onDelete={setPendingDelete}
              onEdit={onEdit}
            />
            <TemplateGroup
              activeTemplateId={activeTemplate?.id ?? null}
              label={t('widgets.generate.promptTemplates.sharedTemplates')}
              templates={sharedTemplates}
              onApply={onApply}
            />
            <TemplateGroup
              activeTemplateId={activeTemplate?.id ?? null}
              label={t('widgets.generate.promptTemplates.defaultTemplates')}
              templates={defaultTemplates}
              onApply={onApply}
            />
          </Stack>
        )}
      </Scrollable>

      {canManagePromptTemplates ? (
        <PopoverListFooter>
          <PromptTemplateTransferActions catalog={catalog} />
        </PopoverListFooter>
      ) : null}

      <ConfirmDialog
        body={t('widgets.generate.promptTemplates.deleteBody', { name: pendingDelete?.name ?? '' })}
        confirmLabel={t('common.delete')}
        isOpen={pendingDelete !== null}
        title={t('widgets.generate.promptTemplates.deleteTitle')}
        onClose={closeDeleteDialog}
        onConfirm={confirmDelete}
      />
    </Stack>
  );
};

/** What the applied template does to the prompt, and the ways out of it. */
const AppliedTemplate = ({
  isMissing,
  isViewMode,
  name,
  onClear,
  onMerge,
  onViewModeChange,
}: {
  isMissing: boolean;
  isViewMode: boolean;
  name: string;
  onClear: () => void;
  onMerge: () => void;
  onViewModeChange?: (viewMode: boolean) => void;
}) => {
  const { t } = useTranslation();
  const headingId = useId();
  const toggleViewMode = useCallback(() => onViewModeChange?.(!isViewMode), [isViewMode, onViewModeChange]);

  return (
    <Stack aria-labelledby={headingId} bg="bg.emphasized" gap="1.5" p="3" role="group" rounded="sm">
      <Text fontSize="md" fontWeight="600" id={headingId} overflowWrap="anywhere">
        {t(`widgets.generate.promptTemplates.${isMissing ? 'appliedMissing' : 'applied'}`, { name })}
      </Text>
      {isMissing ? (
        <Text color="fg.subtle" fontSize="xs">
          {t('widgets.generate.promptTemplates.appliedMissingHelp', { name })}
        </Text>
      ) : null}
      <HStack gap="1" wrap="wrap">
        {onViewModeChange ? (
          <Tooltip content={t(`widgets.generate.promptTemplates.${isViewMode ? 'editAuthored' : 'viewMerged'}`)}>
            <Button size="sm" variant="outline" onClick={toggleViewMode}>
              {isViewMode ? <PencilIcon /> : <EyeIcon />}
              {t(`widgets.generate.promptTemplates.${isViewMode ? 'stopPreview' : 'preview'}`)}
            </Button>
          </Tooltip>
        ) : null}
        <Tooltip content={t('widgets.generate.promptTemplates.mergeIntoPromptHelp')}>
          <Button size="sm" variant="outline" onClick={onMerge}>
            <MergeIcon />
            {t('widgets.generate.promptTemplates.mergeIntoPrompt')}
          </Button>
        </Tooltip>
        <Button size="sm" variant="outline" onClick={onClear}>
          <XIcon />
          {t('widgets.generate.promptTemplates.stopUsing')}
        </Button>
      </HStack>
    </Stack>
  );
};

/** Use authenticated transport for admin CSV/JSON transfers; ordinary anchors omit bearer headers. */
const PromptTemplateTransferActions = ({ catalog }: { catalog: PromptTemplateCatalog }) => {
  const { t } = useTranslation();
  const { notifications } = useGenerationUi();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isBusy, setIsBusy] = useState(false);

  const reportError = useCallback(
    (area: string, caught: unknown, fallback: string) =>
      notifications.reportError({
        area,
        message: getApiErrorMessage(caught, fallback),
        namespace: 'generation',
      }),
    [notifications]
  );

  const runImport = useCallback(
    async (file: File) => {
      const owner = captureAccountScope();
      setIsBusy(true);

      try {
        await catalog.importFile(file, owner);
      } catch (caught) {
        if (!isAccountScopeCurrent(owner)) {
          return;
        }

        reportError('import-prompt-templates', caught, t('widgets.generate.promptTemplates.couldNotImport'));
      } finally {
        setIsBusy(false);
      }
    },
    [catalog, reportError, t]
  );

  const runExport = useCallback(async () => {
    const owner = captureAccountScope();
    setIsBusy(true);

    try {
      const blob = await catalog.exportCsv(owner);

      assertAccountScopeCurrent(owner);
      downloadBlob(blob, 'prompt_templates.csv');
    } catch (caught) {
      if (!isAccountScopeCurrent(owner)) {
        return;
      }

      reportError('export-prompt-templates', caught, t('widgets.generate.promptTemplates.couldNotExport'));
    } finally {
      setIsBusy(false);
    }
  }, [catalog, reportError, t]);

  const pickFile = useCallback(() => fileInputRef.current?.click(), []);
  const handleExport = useCallback(() => void runExport(), [runExport]);

  const handleFileChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.currentTarget.files?.[0];

      if (file) {
        void runImport(file);
      }

      event.currentTarget.value = '';
    },
    [runImport]
  );

  return (
    <>
      <Tooltip content={t('widgets.generate.promptTemplates.importHelp')}>
        <Button disabled={isBusy} size="sm" variant="ghost" onClick={pickFile}>
          <UploadIcon />
          {t('widgets.generate.promptTemplates.import')}
        </Button>
      </Tooltip>
      <Tooltip content={t('widgets.generate.promptTemplates.exportHelp')}>
        <Button disabled={isBusy} size="sm" variant="ghost" onClick={handleExport}>
          <DownloadIcon />
          {t('widgets.generate.promptTemplates.export')}
        </Button>
      </Tooltip>
      <input
        accept=".csv,.json,text/csv,application/json"
        hidden
        ref={fileInputRef}
        type="file"
        onChange={handleFileChange}
      />
    </>
  );
};

const PanelMessage = ({ children }: { children: string }) => (
  <HStack h="full" justify="center" minH="8rem">
    <Text color="fg.subtle" fontSize="md">
      {children}
    </Text>
  </HStack>
);

const TemplateGroup = ({
  activeTemplateId,
  label,
  onApply,
  onDelete,
  onEdit,
  templates,
}: {
  activeTemplateId: string | null;
  label: string;
  templates: PromptTemplateRecord[];
  onApply: (template: PromptTemplateSnapshot) => void;
  onDelete?: (template: PromptTemplateRecord) => void;
  onEdit?: (template: PromptTemplateRecord) => void;
}) => {
  if (templates.length === 0) {
    return null;
  }

  return (
    <Stack gap="0">
      <Text color="fg.subtle" fontSize="xs" fontWeight="700" px="2" textTransform="uppercase">
        {label}
      </Text>
      {templates.map((template) => (
        <TemplateRow
          key={template.id}
          isActive={template.id === activeTemplateId}
          template={template}
          onApply={onApply}
          onDelete={onDelete}
          onEdit={onEdit}
        />
      ))}
    </Stack>
  );
};

const TemplateRow = ({
  isActive,
  onApply,
  onDelete,
  onEdit,
  template,
}: {
  isActive: boolean;
  template: PromptTemplateRecord;
  onApply: (template: PromptTemplateSnapshot) => void;
  onDelete?: (template: PromptTemplateRecord) => void;
  onEdit?: (template: PromptTemplateRecord) => void;
}) => {
  const { t } = useTranslation();
  const handleApply = useCallback(() => onApply(toPromptTemplateSnapshot(template)), [onApply, template]);
  const handleEdit = useCallback(() => onEdit?.(template), [onEdit, template]);
  const handleDelete = useCallback(() => onDelete?.(template), [onDelete, template]);
  const summary = template.positivePrompt || PROMPT_TEMPLATE_PLACEHOLDER;

  return (
    <HStack align="center" gap="0.5">
      <Row
        aria-current={isActive || undefined}
        asChild
        flex="1"
        h="auto"
        justifyContent="start"
        minW="0"
        px="2"
        py="1.5"
        rounded="sm"
        _hover={TEMPLATE_ROW_HOVER_PROPS}
      >
        <button type="button" onClick={handleApply}>
          <TemplateThumbnail template={template} />
          <Stack flex="1" gap="0" minW="0" textAlign="start">
            <Text as="span" fontSize="md" fontWeight={isActive ? '600' : '400'} truncate>
              {template.name}
            </Text>
            <Text as="span" color="fg.muted" fontFamily="mono" fontSize="xs" truncate>
              {summary}
            </Text>
          </Stack>

          {isActive ? <Icon as={CheckIcon} boxSize="3.5" color="accent.fg" flexShrink={0} /> : null}
        </button>
      </Row>
      {onEdit ? (
        <Tooltip content={t('common.edit')}>
          <IconButton
            {...INSET_BUTTON_PROPS}
            aria-label={`${t('common.edit')}: ${template.name}`}
            variant="ghost"
            onClick={handleEdit}
          >
            <PencilIcon />
          </IconButton>
        </Tooltip>
      ) : null}
      {onDelete ? (
        <Tooltip content={t('common.delete')}>
          <IconButton
            {...INSET_BUTTON_PROPS}
            aria-label={`${t('common.delete')}: ${template.name}`}
            colorPalette="red"
            variant="ghost"
            onClick={handleDelete}
          >
            <TrashIcon />
          </IconButton>
        </Tooltip>
      ) : null}
    </HStack>
  );
};

const TemplateThumbnail = ({ template }: { template: PromptTemplateRecord }) => (
  <PromptTemplateImage
    alt=""
    boxSize={THUMBNAIL_SIZE}
    fallback={TEMPLATE_THUMBNAIL_FALLBACK}
    flexShrink="0"
    objectFit="cover"
    rounded="sm"
    template={template}
  />
);
