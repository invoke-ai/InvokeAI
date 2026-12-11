/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { ExternalCatalogFile } from '@features/models/data/api';

import { HStack, Icon, Stack, Text } from '@chakra-ui/react';
import {
  refreshExternalCatalog,
  restoreExternalCatalogFile,
  useExternalCatalogSelector,
} from '@features/models/data/externalCatalogStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Panel } from '@platform/ui/Panel';
import { TriangleAlertIcon } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

/**
 * What an admin has to act on in the external models folder: files that failed to load, and official files that were
 * edited (with a newer shipped version) or deleted. Renders nothing when there is nothing to do, and for users the
 * route refuses.
 */
export const ExternalCatalogNotice = () => {
  const { t } = useTranslation();
  const notify = useNotify();
  const files = useExternalCatalogSelector((snapshot) => snapshot.files);
  const folderError = useExternalCatalogSelector((snapshot) => snapshot.folderError);
  const { isBusy, run } = useScopedAction();
  const [pendingOverwrite, setPendingOverwrite] = useState<string | null>(null);

  useMountEffect(() => {
    void refreshExternalCatalog();
  });

  const withErrors = (files ?? []).filter((file) => file.errors.length > 0);
  const actions = (files ?? []).filter(
    (file) => (file.kind === 'official_modified' && file.update_available) || file.kind === 'official_removed'
  );

  if (withErrors.length === 0 && actions.length === 0 && !folderError) {
    return null;
  }

  const restore = (fileName: string) =>
    run(
      () => restoreExternalCatalogFile(fileName),
      (_message, error) =>
        notify.error(t('models.externalCatalog.restoreFailed', { file: fileName }), getApiErrorMessage(error, ''))
    );

  return (
    <Panel gap="3" p="3" tone="surface">
      <HStack gap="1.5">
        <Icon as={TriangleAlertIcon} boxSize="3.5" color="fg.warning" flexShrink={0} />
        <Text fontSize="md" fontWeight="700">
          {t('models.externalCatalog.title')}
        </Text>
      </HStack>
      {folderError ? (
        <Stack gap="0.5" role="alert">
          <Text color="fg.error" fontSize="xs" fontWeight="600">
            {t('models.externalCatalog.folderUnusable')}
          </Text>
          <Text color="fg.muted" fontSize="xs">
            {folderError}
          </Text>
        </Stack>
      ) : null}
      {withErrors.length > 0 ? (
        <Stack gap="2" role="status">
          <Text color="fg.muted" fontSize="xs">
            {t('models.externalCatalog.errorsIntro')}
          </Text>
          {withErrors.map((file) => (
            <Stack key={file.name} gap="0.5">
              <Text fontSize="xs" fontWeight="600">
                {file.name}
              </Text>
              {file.errors.map((error) => (
                <Text key={`${error.location}:${error.message}`} color="fg.muted" fontSize="xs">
                  {error.location ? `${error.location}: ` : ''}
                  {error.message}
                </Text>
              ))}
            </Stack>
          ))}
        </Stack>
      ) : null}
      {actions.length > 0 ? (
        <Stack gap="2">
          {actions.map((file) => (
            <CatalogFileAction
              key={file.name}
              disabled={isBusy}
              file={file}
              onRestore={() => void restore(file.name)}
              onRequestOverwrite={() => setPendingOverwrite(file.name)}
            />
          ))}
        </Stack>
      ) : null}
      <ConfirmDialog
        body={t('models.externalCatalog.overwriteBody', { file: pendingOverwrite ?? '' })}
        confirmLabel={t('models.externalCatalog.overwrite')}
        isOpen={pendingOverwrite !== null}
        title={t('models.externalCatalog.overwriteQuestion', { file: pendingOverwrite ?? '' })}
        onClose={() => setPendingOverwrite(null)}
        onConfirm={async () => {
          if (pendingOverwrite !== null) {
            await restore(pendingOverwrite);
          }
        }}
      />
    </Panel>
  );
};

const CatalogFileAction = ({
  disabled,
  file,
  onRequestOverwrite,
  onRestore,
}: {
  disabled: boolean;
  file: ExternalCatalogFile;
  onRequestOverwrite: () => void;
  onRestore: () => void;
}) => {
  const { t } = useTranslation();
  const isRemoved = file.kind === 'official_removed';
  const label = isRemoved ? t('models.externalCatalog.restore') : t('models.externalCatalog.overwrite');

  return (
    <HStack gap="2" justify="space-between">
      <Stack gap="0" minW="0">
        <Text fontSize="xs" fontWeight="600" truncate>
          {file.name}
        </Text>
        <Text color="fg.muted" fontSize="xs">
          {isRemoved ? t('models.externalCatalog.removedHint') : t('models.externalCatalog.updateHint')}
        </Text>
      </Stack>
      <Button
        aria-label={t('models.externalCatalog.actionFor', { action: label, file: file.name })}
        disabled={disabled}
        flexShrink={0}
        variant="outline"
        onClick={isRemoved ? onRestore : onRequestOverwrite}
      >
        {label}
      </Button>
    </HStack>
  );
};
