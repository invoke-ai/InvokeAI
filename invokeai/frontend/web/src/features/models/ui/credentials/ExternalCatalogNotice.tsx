/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { ExternalCatalogFile, ExternalCatalogUpdateResult } from '@features/models/data/api';

import { Badge, Flex, HStack, Stack, Text } from '@chakra-ui/react';
import {
  checkExternalCatalogOnline,
  getOlderRevisionRefusal,
  refreshExternalCatalog,
  removeExternalCatalogFile,
  restoreExternalCatalogFile,
  updateExternalCatalogFiles,
  useExternalCatalogSelector,
} from '@features/models/data/externalCatalogStore';
import {
  getExternalCatalogActions,
  isConfirmedExternalCatalogAction,
  isOlderExternalCatalogRestore,
  type ExternalCatalogAction,
} from '@features/models/ui/credentials/externalCatalogActions';
import { getExternalCatalogRevisionLabel } from '@features/models/ui/credentials/externalCatalogRevision';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Panel } from '@platform/ui/Panel';
import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

const STATUS_PALETTE: Record<ExternalCatalogFile['status'], string> = {
  broken: 'red',
  current: 'gray',
  modified: 'orange',
  modified_update_available: 'orange',
  needs_newer_invoke: 'gray',
  new: 'blue',
  own: 'gray',
  removed: 'orange',
  removed_online: 'orange',
  update_available: 'green',
};

/** What the admin is asked to confirm; `revisions` come from the server's refusal of a restore that would go back. */
interface PendingAction {
  action: ExternalCatalogAction;
  file: ExternalCatalogFile;
  revisions?: { available: number; installed: number };
}

const isOlderRestore = (pending: PendingAction): boolean =>
  pending.action === 'restore' && (pending.revisions !== undefined || isOlderExternalCatalogRestore(pending.file));

const confirmBodyKey = (pending: PendingAction | null): string => {
  if (pending?.action === 'overwrite') {
    return pending.file.update_source === 'bundled' ? 'overwriteBodyBundled' : 'overwriteBodyOnline';
  }
  if (pending?.action === 'remove' && pending.file.kind === 'official_modified') {
    return 'removeBodyEdited';
  }
  if (pending && isOlderRestore(pending)) {
    return pending.file.kind === 'official_modified' ? 'restoreBodyOlderEdited' : 'restoreBodyOlder';
  }
  return `${pending?.action ?? 'overwrite'}Body`;
};

const formatTime = (timestamp: string, locale: string | undefined): string =>
  new Intl.DateTimeFormat(locale, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(timestamp));

/**
 * The external models catalog for an admin: the folder's files with their status against the shipped and the online
 * catalog, and the actions each status allows. Always shown to admins; renders nothing for users the route refuses.
 */
export const ExternalCatalogNotice = () => {
  const { i18n, t } = useTranslation();
  const notify = useNotify();
  const files = useExternalCatalogSelector((snapshot) => snapshot.files);
  const folderError = useExternalCatalogSelector((snapshot) => snapshot.folderError);
  const checkedAt = useExternalCatalogSelector((snapshot) => snapshot.onlineCheckedAt);
  const attemptedAt = useExternalCatalogSelector((snapshot) => snapshot.onlineAttemptedAt);
  const onlineError = useExternalCatalogSelector((snapshot) => snapshot.onlineError);
  // A check that succeeded can still carry a note (refused index entries): it is a failure only when the latest attempt
  // is newer than the last success.
  const checkFailed =
    onlineError !== null &&
    attemptedAt !== null &&
    (checkedAt === null || Date.parse(attemptedAt) > Date.parse(checkedAt));
  const { isBusy, run } = useScopedAction();
  const [running, setRunning] = useState<'check' | 'update-all' | null>(null);
  const [pending, setPending] = useState<PendingAction | null>(null);
  const confirming = useRef<PendingAction | null>(null);

  useMountEffect(() => {
    void refreshExternalCatalog();
  });

  if (files === null) {
    return null;
  }

  const hasUpdates = files.some((file) => file.status === 'update_available');

  const reportResults = (results: ExternalCatalogUpdateResult[]) => {
    const written = results.filter((result) => result.outcome === 'updated' || result.outcome === 'added');
    const changed = written.filter((result) => typeof result.replaced_revision !== 'number');

    written
      .filter((result) => typeof result.replaced_revision === 'number')
      .forEach((result) =>
        notify.info(
          t('models.externalCatalog.restoredOlder', {
            file: result.name,
            replaced: result.replaced_revision,
            revision: result.revision,
          })
        )
      );
    results.forEach((result) => {
      if (result.outcome === 'failed') {
        notify.error(t('models.externalCatalog.updateFailed', { file: result.name }), result.message);
      } else if (result.outcome === 'skipped') {
        notify.info(t('models.externalCatalog.skipped', { file: result.name }), result.message);
      }
    });
    if (changed.length > 0) {
      notify.success(t('models.externalCatalog.updateDone', { count: changed.length }));
    }
  };

  const perform = (title: string, work: () => Promise<void>) =>
    run(work, (_message, error) => notify.error(title, getApiErrorMessage(error, '')));

  const check = async () => {
    setRunning('check');
    await perform(t('models.externalCatalog.checkFailed'), checkExternalCatalogOnline);
    setRunning(null);
  };

  const updateAll = async () => {
    setRunning('update-all');
    await perform(t('models.externalCatalog.updateAllFailed'), async () =>
      reportResults(await updateExternalCatalogFiles(null))
    );
    setRunning(null);
  };

  const apply = (file: ExternalCatalogFile, action: ExternalCatalogAction, allowOlder = false) =>
    perform(t(`models.externalCatalog.fileActionFailed.${action}`, { file: file.name }), async () => {
      switch (action) {
        case 'update':
        case 'add':
          reportResults(await updateExternalCatalogFiles([file.name]));
          break;
        case 'overwrite':
          reportResults(await updateExternalCatalogFiles([file.name], [file.name]));
          break;
        case 'restore':
          // The restore route falls back to the shipped file where the online one cannot be used. When that is older
          // than the installed revision and the admin has not confirmed it, the server refuses and says which revisions
          // are involved: the same dialog asks, and its confirmation retries with the opt-in.
          try {
            reportResults(await restoreExternalCatalogFile(file.name, allowOlder));
          } catch (error) {
            const revisions = getOlderRevisionRefusal(error);

            if (revisions === null || allowOlder) {
              throw error;
            }
            setPending({ action, file, revisions });
          }
          break;
        case 'remove':
          await removeExternalCatalogFile(file.name);
          break;
      }
    });

  const request = (file: ExternalCatalogFile, action: ExternalCatalogAction) =>
    isConfirmedExternalCatalogAction(file, action) ? setPending({ action, file }) : void apply(file, action);

  const withErrors = files.filter((file) => file.errors.length > 0);

  return (
    <Panel gap="3" p="3" tone="surface">
      <Flex align="center" gap="2" justify="space-between" wrap="wrap">
        <Stack gap="0" minW="0">
          <Text fontSize="md" fontWeight="700">
            {t('models.externalCatalog.title')}
          </Text>
          <Text color="fg.muted" fontSize="xs">
            {checkFailed && attemptedAt
              ? t('models.externalCatalog.checkFailedAt', { time: formatTime(attemptedAt, i18n.resolvedLanguage) })
              : checkedAt
                ? t('models.externalCatalog.checkedAt', { time: formatTime(checkedAt, i18n.resolvedLanguage) })
                : t('models.externalCatalog.neverChecked')}
          </Text>
        </Stack>
        <HStack gap="2">
          {hasUpdates ? (
            <Button
              disabled={isBusy}
              loading={running === 'update-all'}
              size="sm"
              variant="outline"
              onClick={() => void updateAll()}
            >
              {t('models.externalCatalog.updateAll')}
            </Button>
          ) : null}
          <Button
            disabled={isBusy}
            loading={running === 'check'}
            size="sm"
            variant="outline"
            onClick={() => void check()}
          >
            {t('models.externalCatalog.check')}
          </Button>
        </HStack>
      </Flex>
      {onlineError ? (
        <Stack gap="0.5" role={checkFailed ? 'alert' : 'status'}>
          <Text color={checkFailed ? 'fg.error' : 'fg.warning'} fontSize="xs" fontWeight="600">
            {checkFailed ? t('models.externalCatalog.onlineError') : t('models.externalCatalog.onlineNote')}
          </Text>
          <Text color="fg.muted" fontSize="xs">
            {onlineError}
          </Text>
        </Stack>
      ) : null}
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
        <Text color="fg.muted" fontSize="xs" role="status">
          {t('models.externalCatalog.errorsIntro')}
        </Text>
      ) : null}
      <Stack gap="0" role="list">
        {files.map((file) => (
          <CatalogFileRow key={file.name} disabled={isBusy} file={file} onAction={request} />
        ))}
      </Stack>
      <ConfirmDialog
        body={t(`models.externalCatalog.confirm.${confirmBodyKey(pending)}`, {
          file: pending?.file.name ?? '',
          installed: pending?.revisions?.installed ?? pending?.file.installed_revision ?? '',
          older: pending?.revisions?.available ?? pending?.file.restore_revision ?? '',
        })}
        confirmLabel={t(`models.externalCatalog.actions.${pending?.action ?? 'overwrite'}`)}
        isOpen={pending !== null}
        title={t(`models.externalCatalog.confirm.${pending?.action ?? 'overwrite'}Title`, {
          file: pending?.file.name ?? '',
        })}
        onClose={() => {
          // The dialog closes after its confirmation ran. When that confirmation was refused with a question of its own
          // (a restore that turns out to go back), the new question stays open.
          const confirmed = confirming.current;

          confirming.current = null;
          setPending((current) => (confirmed !== null && current !== confirmed ? current : null));
        }}
        onConfirm={async () => {
          if (pending !== null) {
            confirming.current = pending;
            await apply(pending.file, pending.action, isOlderRestore(pending));
          }
        }}
      />
    </Panel>
  );
};

const CatalogFileRow = ({
  disabled,
  file,
  onAction,
}: {
  disabled: boolean;
  file: ExternalCatalogFile;
  onAction: (file: ExternalCatalogFile, action: ExternalCatalogAction) => void;
}) => {
  const { t } = useTranslation();
  const label = getExternalCatalogRevisionLabel(file);
  const revision =
    label === null
      ? null
      : label.kind === 'change'
        ? t('models.externalCatalog.revisionChange', { local: label.local, online: label.target })
        : t('models.externalCatalog.revision', { local: label.revision });
  const actions = getExternalCatalogActions(file);

  return (
    <Stack borderColor="border.subtle" borderTopWidth="1px" gap="0.5" py="1.5" role="listitem">
      <Flex align="center" gap="2" justify="space-between">
        <HStack flex="1" gap="2" minW="0">
          <Text fontSize="xs" fontWeight="600" minW="0" title={file.name} truncate>
            {file.name}
          </Text>
          <Badge colorPalette={STATUS_PALETTE[file.status]} flexShrink={0} size="md" variant="surface">
            {t(`models.externalCatalog.status.${file.status}`)}
          </Badge>
          {revision ? (
            <Text color="fg.muted" flexShrink={0} fontSize="xs">
              {revision}
            </Text>
          ) : null}
          {(file.status === 'update_available' || file.status === 'modified_update_available') && file.update_source ? (
            <Text color="fg.muted" flexShrink={0} fontSize="xs">
              {t(`models.externalCatalog.source.${file.update_source}`)}
            </Text>
          ) : null}
          {file.status === 'needs_newer_invoke' && file.required_version ? (
            <Text color="fg.muted" fontSize="xs" truncate>
              {t('models.externalCatalog.requiresVersion', { version: file.required_version })}
            </Text>
          ) : null}
        </HStack>
        <HStack flexShrink={0} gap="1.5">
          {actions.map((action) => {
            const label = t(`models.externalCatalog.actions.${action}`);

            return (
              <Button
                key={action}
                aria-label={t('models.externalCatalog.actionFor', { action: label, file: file.name })}
                disabled={disabled}
                size="xs"
                variant="outline"
                onClick={() => onAction(file, action)}
              >
                {label}
              </Button>
            );
          })}
        </HStack>
      </Flex>
      {file.errors.map((error) => (
        <Text key={`${error.location}:${error.message}`} color="fg.muted" fontSize="xs" ps="2">
          {error.location ? `${error.location}: ` : ''}
          {error.message}
        </Text>
      ))}
    </Stack>
  );
};
