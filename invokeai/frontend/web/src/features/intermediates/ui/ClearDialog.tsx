import type {
  IntermediatesAffectedDocumentKind,
  IntermediatesCleanupMode,
  IntermediatesPreview,
} from '@features/intermediates/core/types';
/* eslint-disable react-perf/jsx-no-new-function-as-prop */

import { Alert, Box, chakra, Checkbox, Input, Portal, Spinner, Stack, Text } from '@chakra-ui/react';
import { getUserLabel } from '@features/identity';
import { formatBytes } from '@platform/i18n/languages';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { useCallback, useId, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

const AFFECTED_DOCUMENT_LABELS = {
  client_state: 'intermediates.dialog.affectedClientState',
  project: 'intermediates.dialog.affectedProject',
  project_workspace: 'intermediates.dialog.affectedProjectWorkspace',
  quarantined_project: 'intermediates.dialog.affectedQuarantinedProject',
  workflow: 'intermediates.dialog.affectedWorkflow',
} as const satisfies Record<IntermediatesAffectedDocumentKind, string>;

export interface ClearDialogState {
  mode: IntermediatesCleanupMode;
  /** Null until the server preview arrives; a confirmation is only ever offered for a fresh preview. */
  preview: IntermediatesPreview | null;
  previewError: string | null;
  isStarting: boolean;
  startError: string | null;
}

export interface ClearDialogProps {
  state: ClearDialogState | null;
  /** Documents owned by anyone else name their owner; null in single-user mode. */
  currentUserId: string | null;
  /** Force previews for administrators may include other accounts' documents; others' are never touched. */
  canManageEveryone: boolean;
  /** Where focus lands when the dialog closes. */
  getFinalFocus: () => HTMLElement | null;
  onClose: () => void;
  onConfirm: () => void;
  onRetryPreview: () => void;
  /** Re-previews in the other mode; force also deletes items saved documents still reference. */
  onModeChange: (mode: IntermediatesCleanupMode) => void;
}

const Impact = ({ preview }: { preview: IntermediatesPreview }) => {
  const { i18n, t } = useTranslation();
  const { impact } = preview;
  const referenced = impact.keepReferencedImages + impact.keepReferencedVideos;
  const active = impact.keepActiveImages + impact.keepActiveVideos;
  const recent = impact.keepRecentImages + impact.keepRecentVideos;
  const kept = referenced + active + recent;
  const nothing = impact.deleteImages + impact.deleteVideos === 0;

  return (
    <Stack gap="1.5">
      <Text fontSize="lg" fontWeight="600">
        {nothing
          ? t('intermediates.dialog.nothing')
          : t('intermediates.dialog.summary', {
              images: t('intermediates.counts.images', { count: impact.deleteImages }),
              projects: t('intermediates.counts.projects', { count: preview.targetRows }),
              videos: t('intermediates.counts.videos', { count: impact.deleteVideos }),
            })}
      </Text>
      {nothing ? null : (
        <Text fontSize="md">
          {impact.unknownSizeCount > 0 && impact.reclaimableBytes === 0
            ? t('intermediates.dialog.reclaimUnknown')
            : t('intermediates.dialog.reclaim', { size: formatBytes(impact.reclaimableBytes) })}
          {impact.unknownSizeCount > 0 && impact.reclaimableBytes > 0
            ? ` ${t('intermediates.dialog.reclaimPartial', { count: impact.unknownSizeCount })}`
            : ''}
        </Text>
      )}
      {kept > 0 ? (
        <Text color="fg.muted" fontSize="md">
          {t('intermediates.dialog.kept', { count: kept })}{' '}
          {t('intermediates.dialog.keptReasons', {
            reasons: new Intl.ListFormat(i18n.resolvedLanguage, { style: 'long', type: 'conjunction' }).format(
              (
                [
                  ['keptReferenced', referenced],
                  ['keptActive', active],
                  ['keptRecent', recent],
                ] as const
              )
                .filter(([, count]) => count > 0)
                .map(([key, count]) =>
                  t(`intermediates.dialog.${key}`, { items: t('intermediates.counts.items', { count }) })
                )
            ),
          })}
        </Text>
      ) : null}
    </Stack>
  );
};

const AffectedDocuments = ({
  currentUserId,
  preview,
}: {
  currentUserId: string | null;
  preview: IntermediatesPreview;
}) => {
  const { t } = useTranslation();
  const hidden = preview.affectedDocumentsTotal - preview.affectedDocuments.length;

  if (preview.affectedDocuments.length === 0) {
    return null;
  }

  return (
    <Stack gap="1">
      <Text fontSize="md" fontWeight="600">
        {t('intermediates.dialog.affected')}
      </Text>
      <Stack as="ul" gap="0.5" maxH="32" overflowY="auto" ps="4">
        {preview.affectedDocuments.map((document) => (
          <Text as="li" fontSize="md" key={`${document.kind}:${document.userId}:${document.ownerId}`}>
            {t(AFFECTED_DOCUMENT_LABELS[document.kind], {
              count: document.references,
              name: document.name ?? document.ownerId,
            })}
            {currentUserId !== null && document.userId !== currentUserId ? (
              <Text as="span" color="fg.muted">
                {' '}
                {t('intermediates.dialog.affectedOwner', {
                  owner:
                    getUserLabel({ email: document.userEmail, username: document.userUsername }) ||
                    t('intermediates.owner.unknownAccount'),
                })}
              </Text>
            ) : null}
          </Text>
        ))}
        {hidden > 0 ? (
          <Text as="li" color="fg.muted" fontSize="md">
            {t('intermediates.dialog.affectedMore', { count: hidden })}
          </Text>
        ) : null}
      </Stack>
    </Stack>
  );
};

/**
 * One confirmation for both modes. The default deletes only safe items; the advanced disclosure switches to a force
 * preview, which adds the affected documents, an acknowledgement and a typed confirmation.
 */
export const ClearDialog = ({
  canManageEveryone,
  currentUserId,
  getFinalFocus,
  onClose,
  onConfirm,
  onModeChange,
  onRetryPreview,
  state,
}: ClearDialogProps) => {
  const { t } = useTranslation();
  // In the active language: the word is shown to be typed, so it must read as one.
  const confirmWord = t('intermediates.dialog.confirmWord');
  // The acknowledgement and typed word belong to one preview; a re-preview (mode switch, retry) starts over.
  const [confirmation, setConfirmation] = useState<{ previewId: string; acknowledged: boolean; typed: string }>({
    acknowledged: false,
    previewId: '',
    typed: '',
  });
  const confirmInputId = useId();
  const cancelRef = useRef<HTMLButtonElement | null>(null);
  const isForce = state?.mode === 'force';
  const preview = state?.preview ?? null;
  const acknowledged = confirmation.previewId === preview?.previewId && confirmation.acknowledged;
  const typed = confirmation.previewId === preview?.previewId ? confirmation.typed : '';
  const setAcknowledged = (value: boolean) =>
    setConfirmation({ acknowledged: value, previewId: preview?.previewId ?? '', typed });
  const setTyped = (value: string) =>
    setConfirmation({ acknowledged, previewId: preview?.previewId ?? '', typed: value });
  const nothingToDelete = preview !== null && preview.impact.deleteImages + preview.impact.deleteVideos === 0;
  const forceReady = !isForce || (acknowledged && typed.trim() === confirmWord);
  const canConfirm = preview !== null && !nothingToDelete && forceReady && !state?.isStarting;

  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open && !state?.isStarting) {
        onClose();
      }
    },
    [onClose, state?.isStarting]
  );
  const handleExitComplete = useCallback(() => {
    setConfirmation({ acknowledged: false, previewId: '', typed: '' });
    // The library's deferred focus return is not reliable once the content has unmounted; land it ourselves.
    getFinalFocus()?.focus({ preventScroll: true });
  }, [getFinalFocus]);

  return (
    <Dialog.Root
      closeOnEscape={!state?.isStarting}
      closeOnInteractOutside={!state?.isStarting}
      finalFocusEl={getFinalFocus}
      // Cancel, not the force toggle: Space on a first-tabbable checkbox would switch to a force preview.
      initialFocusEl={() => cancelRef.current}
      lazyMount
      open={state !== null}
      role="alertdialog"
      size="sm"
      unmountOnExit
      onExitComplete={handleExitComplete}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header>
              <Dialog.Title>
                {isForce ? t('intermediates.dialog.forceTitle') : t('intermediates.dialog.title')}
              </Dialog.Title>
            </Dialog.Header>
            <Dialog.Body>
              <Stack gap="3">
                {/* zag snapshots aria-describedby at open, so the Description must exist before the preview lands. */}
                <Dialog.Description asChild>
                  <Box aria-busy={(preview === null && !state?.previewError) || undefined} aria-live="polite">
                    {state?.previewError ? (
                      <Alert.Root status="error" variant="surface">
                        <Alert.Indicator />
                        <Alert.Content>
                          <Alert.Description>{state.previewError}</Alert.Description>
                        </Alert.Content>
                        <Button size="sm" variant="outline" onClick={onRetryPreview}>
                          {t('common.retry')}
                        </Button>
                      </Alert.Root>
                    ) : preview === null ? (
                      <Stack align="center" direction="row" gap="2">
                        <Spinner color="fg.muted" />
                        <Text color="fg.muted" fontSize="md">
                          {t('intermediates.dialog.loadingPreview')}
                        </Text>
                      </Stack>
                    ) : (
                      <Impact preview={preview} />
                    )}
                  </Box>
                </Dialog.Description>
                <Checkbox.Root
                  checked={isForce}
                  colorPalette="red"
                  disabled={state?.isStarting}
                  onCheckedChange={(event) => onModeChange(event.checked === true ? 'force' : 'safe')}
                >
                  <Checkbox.HiddenInput />
                  <Checkbox.Control />
                  <Checkbox.Label fontSize="md">{t('intermediates.dialog.forceToggle')}</Checkbox.Label>
                </Checkbox.Root>
                {isForce ? (
                  <Alert.Root status="warning" variant="surface">
                    <Alert.Indicator />
                    <Alert.Content>
                      <Alert.Description>
                        {t(
                          canManageEveryone
                            ? 'intermediates.dialog.forceWarning'
                            : 'intermediates.dialog.forceWarningOwn'
                        )}
                      </Alert.Description>
                    </Alert.Content>
                  </Alert.Root>
                ) : null}
                {isForce && preview ? <AffectedDocuments currentUserId={currentUserId} preview={preview} /> : null}
                {isForce && preview && !nothingToDelete ? (
                  <Stack gap="2">
                    <Checkbox.Root
                      checked={acknowledged}
                      colorPalette="red"
                      onCheckedChange={(event) => setAcknowledged(event.checked === true)}
                    >
                      <Checkbox.HiddenInput />
                      <Checkbox.Control />
                      <Checkbox.Label fontSize="md">{t('intermediates.dialog.acknowledge')}</Checkbox.Label>
                    </Checkbox.Root>
                    <Stack gap="1">
                      <chakra.label fontSize="md" htmlFor={confirmInputId}>
                        {t('intermediates.dialog.typeToConfirm', { word: confirmWord })}
                      </chakra.label>
                      <Input
                        autoComplete="off"
                        id={confirmInputId}
                        spellCheck={false}
                        value={typed}
                        onChange={(event) => setTyped(event.currentTarget.value)}
                      />
                    </Stack>
                  </Stack>
                ) : null}
                {state?.startError ? (
                  <Text color="fg.error" fontSize="md" role="alert">
                    {state.startError}
                  </Text>
                ) : null}
              </Stack>
            </Dialog.Body>
            <Dialog.Footer>
              <Button ref={cancelRef} disabled={state?.isStarting} variant="ghost" onClick={onClose}>
                {t('common.cancel')}
              </Button>
              <Button
                colorPalette="red"
                disabled={!canConfirm}
                loading={state?.isStarting}
                variant="solid"
                onClick={onConfirm}
              >
                {isForce ? t('intermediates.dialog.forceConfirm') : t('intermediates.dialog.confirm')}
              </Button>
            </Dialog.Footer>
            <Dialog.CloseTrigger asChild>
              <CloseButton disabled={state?.isStarting} />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
