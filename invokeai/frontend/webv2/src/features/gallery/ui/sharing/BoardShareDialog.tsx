import type { GallerySharingRow, GallerySharingView } from '@features/gallery/core/boardSharing';
import type {
  GalleryBoard,
  GalleryBoardMembers,
  GalleryGeneralAccess,
  GalleryMemberRole,
  GalleryPerson,
} from '@features/gallery/core/types';
import type { RefObject } from 'react';

import { Badge, createListCollection, HStack, Icon, Portal, Spinner, Stack, Text } from '@chakra-ui/react';
import { canOnBoard, isOwnGalleryBoard } from '@features/gallery/core/boardAccess';
import { getGallerySharingView } from '@features/gallery/core/boardSharing';
import { galleryBoardMembersOptions } from '@features/gallery/data/queries';
import { useGalleryUi } from '@features/gallery/ui/GalleryUiContext';
import { useGalleryWidget } from '@features/gallery/ui/GalleryWidgetContext';
import { useAuthSession } from '@features/identity';
import { PeoplePicker } from '@features/identity/people';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { Avatar } from '@platform/ui/Avatar';
import { Button, CloseButton } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Dialog } from '@platform/ui/Dialog';
import { Select } from '@platform/ui/Select';
import { useQuery } from '@tanstack/react-query';
import { ArrowRightLeftIcon, LogOutIcon, TriangleAlertIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { getRoleLabelKey, ROLE_OPTIONS } from './roleOptions';
import { useBoardSharingWrites } from './useBoardSharingWrites';

const SELECT_POSITIONING = { hideWhenDetached: true, strategy: 'fixed' } as const;
const GENERAL_ACCESS_WIDTH = { base: 'full', sm: '16rem' } as const;

const GENERAL_ACCESS_OPTIONS = [
  { labelKey: 'widgets.gallery.boardAccess.general.restricted', value: 'restricted' },
  { labelKey: 'widgets.gallery.boardAccess.general.viewer', value: 'viewer' },
  { labelKey: 'widgets.gallery.boardAccess.general.contributor', value: 'contributor' },
] as const satisfies readonly { labelKey: string; value: GalleryGeneralAccess }[];

const REMOVE_VALUE = 'remove';

type Step = 'share' | 'transfer';

/** Opened from the board menu; `board` is the listing's live copy, so a null closes it. */
export const BoardShareDialog = ({ board, onClose }: { board: GalleryBoard | null; onClose: () => void }) => {
  const { generation, isOpen, release, value: shown } = useExitRetainedValue(board);
  const doneRef = useRef<HTMLButtonElement | null>(null);
  const handleOpenChange = useCallback(
    (details: { open: boolean }) => {
      if (!details.open) {
        onClose();
      }
    },
    [onClose]
  );
  // A read-only list starts on Done rather than on Leave board; a manager starts on Add people.
  const getInitialFocus = useCallback(
    () => (board && !canOnBoard(board, 'manage_members') ? doneRef.current : null),
    [board]
  );

  return (
    <Dialog.Root
      initialFocusEl={getInitialFocus}
      open={isOpen}
      scrollBehavior="inside"
      size="md"
      onExitComplete={release}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            {shown ? (
              <BoardShareBody key={generation} board={shown} doneRef={doneRef} isOpen={isOpen} onClose={onClose} />
            ) : null}
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};

const BoardShareBody = ({
  board,
  doneRef,
  isOpen,
  onClose,
}: {
  board: GalleryBoard;
  doneRef: RefObject<HTMLButtonElement | null>;
  isOpen: boolean;
  onClose: () => void;
}) => {
  const { t } = useTranslation();
  const selfId = useAuthSession().user?.user_id ?? null;
  const membersQuery = useQuery({ ...galleryBoardMembersOptions(board.id), enabled: isOpen });
  const view = membersQuery.data ? getGallerySharingView(board, membersQuery.data, selfId) : null;
  const canManage = canOnBoard(board, 'manage_members');
  const [step, setStep] = useState<Step>('share');
  const [error, setError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState('');
  const writes = useBoardSharingWrites(board.id, setError, setAnnouncement);
  const focusTransferOnReturnRef = useRef(false);
  const ownerName = board.ownerName ?? t('widgets.gallery.boardAccess.deletedOwner');
  const name = board.name;

  const openTransfer = useCallback(() => {
    setError(null);
    setStep('transfer');
  }, []);
  const closeTransfer = useCallback(() => {
    focusTransferOnReturnRef.current = true;
    setError(null);
    setStep('share');
  }, []);
  // Back from the transfer step returns focus to the control that opened it.
  const transferButtonRef = useCallback((node: HTMLButtonElement | null) => {
    if (node && focusTransferOnReturnRef.current) {
      focusTransferOnReturnRef.current = false;
      node.focus();
    }
  }, []);

  return (
    <>
      <Dialog.Header pe="10">
        <Stack gap="0.5" minW="0">
          <Dialog.Title truncate>
            {step === 'transfer'
              ? t('widgets.gallery.sharing.transferTitle', { name })
              : canManage
                ? t('widgets.gallery.sharing.title', { name })
                : t('widgets.gallery.sharing.readOnlyTitle', { name })}
          </Dialog.Title>
          {isOwnGalleryBoard(board) ? null : (
            <Text color="fg.muted" fontSize="md" truncate>
              {t('widgets.gallery.sharing.ownedBy', { owner: ownerName })}
            </Text>
          )}
        </Stack>
      </Dialog.Header>
      <Text aria-live="polite" role="status" srOnly>
        {announcement}
      </Text>
      {step === 'transfer' && view ? (
        <TransferStep
          board={board}
          error={error}
          isSelfOwner={membersQuery.data?.owner?.userId === selfId}
          ownerName={membersQuery.data?.owner?.displayName ?? ownerName}
          view={view}
          onBack={closeTransfer}
          onDone={onClose}
          onTransfer={writes.transfer}
        />
      ) : (
        <>
          <Dialog.Body>
            <Stack gap="5">
              {canManage ? (
                <AddPeopleSection disabled={!view} excludedIds={view?.excludedIds} onAdd={writes.setMember} />
              ) : null}
              {error ? (
                <Text color="fg.error" fontSize="md" role="alert">
                  {error}
                </Text>
              ) : null}
              <PeopleSection
                members={membersQuery.data}
                status={membersQuery.status}
                view={view}
                onChangeRole={writes.setMember}
                onRemove={writes.removeMember}
                onRetry={membersQuery.refetch}
              />
              <GeneralAccessSection board={board} />
              {view?.canTransfer || view?.canLeave ? (
                <HStack gap="2" wrap="wrap">
                  {view.canTransfer ? (
                    <Button ref={transferButtonRef} size="lg" variant="outline" onClick={openTransfer}>
                      <ArrowRightLeftIcon />
                      {t('widgets.gallery.sharing.transfer')}
                    </Button>
                  ) : null}
                  {view.canLeave && selfId !== null ? (
                    <LeaveBoardButton board={board} selfId={selfId} onLeave={writes.leave} onLeft={onClose} />
                  ) : null}
                </HStack>
              ) : null}
            </Stack>
          </Dialog.Body>
          <Dialog.Footer>
            <Button ref={doneRef} onClick={onClose}>
              {t('common.done')}
            </Button>
          </Dialog.Footer>
        </>
      )}
    </>
  );
};

const AddPeopleSection = ({
  disabled,
  excludedIds,
  onAdd,
}: {
  disabled: boolean;
  excludedIds: readonly string[] | undefined;
  onAdd: (person: GalleryPerson, role: GalleryMemberRole) => Promise<void>;
}) => {
  const { t } = useTranslation();
  const headingId = useId();
  const [role, setRole] = useState<GalleryMemberRole>('viewer');
  const handleSelect = useCallback((person: GalleryPerson) => void onAdd(person, role), [onAdd, role]);
  const handleRoleChange = useCallback((next: RoleItem['value']) => {
    if (next !== REMOVE_VALUE) {
      setRole(next);
    }
  }, []);

  return (
    <Stack aria-labelledby={headingId} as="section" gap="1.5">
      <SectionHeading id={headingId}>{t('widgets.gallery.sharing.addPeople')}</SectionHeading>
      <HStack align="start" gap="2">
        <PeoplePicker
          aria-label={t('widgets.gallery.sharing.addPeople')}
          disabled={disabled}
          excludedIds={excludedIds}
          onSelect={handleSelect}
        />
        <RoleSelect
          aria-label={t('widgets.gallery.sharing.newMemberRole')}
          disabled={disabled}
          value={role}
          onChange={handleRoleChange}
        />
      </HStack>
    </Stack>
  );
};

const PeopleSection = ({
  members,
  onChangeRole,
  onRemove,
  onRetry,
  status,
  view,
}: {
  members: GalleryBoardMembers | undefined;
  onChangeRole: (person: GalleryPerson, role: GalleryMemberRole) => Promise<void>;
  onRemove: (person: GalleryPerson) => Promise<void>;
  onRetry: () => unknown;
  status: 'error' | 'pending' | 'success';
  view: GallerySharingView | null;
}) => {
  const { t } = useTranslation();
  const headingId = useId();
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const [confirmingRemoval, setConfirmingRemoval] = useState<GalleryPerson | null>(null);
  const confirmedFocusRef = useRef<HTMLElement | null>(null);
  const handleRetry = useCallback(() => void onRetry(), [onRetry]);
  // The removed row takes its focused control with it: focus moves to the next row's control, else to the heading.
  const getFocusAfterRemoving = useCallback((userId: string): HTMLElement | null => {
    const rows = Array.from(listRef.current?.querySelectorAll<HTMLElement>('[data-person-row]') ?? []);
    const index = rows.findIndex((row) => row.dataset.personRow === userId);
    const next = rows
      .slice(index + 1)
      .map((row) => row.querySelector<HTMLElement>('button'))
      .find((control) => control !== null);

    return next ?? headingRef.current;
  }, []);
  const removeAndMoveFocus = useCallback(
    (person: GalleryPerson) => {
      const target = getFocusAfterRemoving(person.userId);

      // After the select has returned focus to its trigger.
      requestAnimationFrame(() => target?.focus());
      void onRemove(person);
    },
    [getFocusAfterRemoving, onRemove]
  );
  const confirmRemoval = useCallback(() => {
    if (confirmingRemoval) {
      confirmedFocusRef.current = getFocusAfterRemoving(confirmingRemoval.userId);
      void onRemove(confirmingRemoval);
    }
  }, [confirmingRemoval, getFocusAfterRemoving, onRemove]);
  const closeConfirmation = useCallback(() => setConfirmingRemoval(null), []);
  // Cancelling returns to the Remove button that opened it; a confirmed removal took that button away.
  const getFocusAfterConfirmation = useCallback(() => {
    const target = confirmedFocusRef.current;
    confirmedFocusRef.current = null;
    return target;
  }, []);

  return (
    <Stack aria-labelledby={headingId} as="section" gap="1.5">
      <SectionHeading ref={headingRef} id={headingId}>
        {t('widgets.gallery.sharing.peopleHeading')}
      </SectionHeading>
      {view && members ? (
        <Stack ref={listRef} aria-labelledby={headingId} as="ul" gap="0" listStyleType="none">
          {view.rows.map((row) => (
            <PersonRow
              key={row.person.userId}
              row={row}
              onChangeRole={onChangeRole}
              onConfirmRemoval={setConfirmingRemoval}
              onRemove={removeAndMoveFocus}
            />
          ))}
        </Stack>
      ) : status === 'error' ? (
        <HStack gap="2">
          <Text color="fg.error" fontSize="md" role="alert">
            {t('widgets.gallery.sharing.loadFailed')}
          </Text>
          <Button size="md" variant="outline" onClick={handleRetry}>
            {t('common.retry')}
          </Button>
        </HStack>
      ) : (
        <HStack color="fg.muted" gap="2" py="2">
          <Spinner size="md" />
          <Text fontSize="md">{t('common.loading')}</Text>
        </HStack>
      )}
      <ConfirmDialog
        body={t('widgets.gallery.sharing.removeDeactivatedBody', { name: confirmingRemoval?.displayName ?? '' })}
        confirmLabel={t('widgets.gallery.sharing.removeAccess')}
        finalFocusEl={getFocusAfterConfirmation}
        isOpen={confirmingRemoval !== null}
        title={t('widgets.gallery.sharing.removeDeactivatedTitle', { name: confirmingRemoval?.displayName ?? '' })}
        onClose={closeConfirmation}
        onConfirm={confirmRemoval}
      />
    </Stack>
  );
};

const PersonRow = ({
  onChangeRole,
  onConfirmRemoval,
  onRemove,
  row,
}: {
  onChangeRole: (person: GalleryPerson, role: GalleryMemberRole) => Promise<void>;
  onConfirmRemoval: (person: GalleryPerson) => void;
  onRemove: (person: GalleryPerson) => void;
  row: GallerySharingRow;
}) => {
  const { t } = useTranslation();
  const { person, role } = row;
  const handleRoleChange = useCallback(
    (next: RoleItem['value']) => {
      if (next === REMOVE_VALUE) {
        onRemove(person);
      } else if (next !== role) {
        void onChangeRole(person, next);
      }
    },
    [onChangeRole, onRemove, person, role]
  );
  const handleRemove = useCallback(() => onConfirmRemoval(person), [onConfirmRemoval, person]);
  const roleLabel = role === 'owner' ? t('widgets.gallery.sharing.owner') : t(getRoleLabelKey(role));

  return (
    <HStack as="li" data-person-row={person.userId} gap="2.5" minH="11" minW="0" py="1">
      <Avatar colorKey={person.userId} name={person.displayName} size="md" />
      <Stack flex="1" gap="0" minW="0">
        <HStack gap="1.5" minW="0">
          <Text fontSize="md" fontWeight="500" truncate>
            {person.displayName}
          </Text>
          {row.isSelf ? (
            <Badge flexShrink={0} fontSize="xs" variant="surface">
              {t('widgets.gallery.sharing.you')}
            </Badge>
          ) : null}
          {person.isActive ? null : (
            <Badge colorPalette="gray" flexShrink={0} fontSize="xs" variant="outline">
              {t('widgets.gallery.sharing.deactivated')}
            </Badge>
          )}
        </HStack>
        {person.email && person.email !== person.displayName ? (
          <Text color="fg.muted" fontSize="sm" truncate>
            {person.email}
          </Text>
        ) : null}
      </Stack>
      {role !== 'owner' && row.canChangeRole ? (
        <RoleSelect
          aria-label={t('widgets.gallery.sharing.roleFor', { name: person.displayName })}
          value={role}
          withRemove
          onChange={handleRoleChange}
        />
      ) : (
        <HStack flexShrink={0} gap="2">
          <Text color="fg.muted" fontSize="md">
            {roleLabel}
          </Text>
          {row.canRemove ? (
            <Button
              aria-label={t('widgets.gallery.sharing.removeAccessFor', { name: person.displayName })}
              size="md"
              variant="ghost"
              onClick={handleRemove}
            >
              {t('widgets.gallery.sharing.removeAccess')}
            </Button>
          ) : null}
        </HStack>
      )}
    </HStack>
  );
};

interface RoleItem {
  hintKey?: string;
  label: string;
  value: GalleryMemberRole | typeof REMOVE_VALUE;
}

const RoleSelect = ({
  'aria-label': ariaLabel,
  disabled,
  onChange,
  value,
  withRemove = false,
}: {
  'aria-label': string;
  disabled?: boolean;
  value: GalleryMemberRole;
  /** Adds Remove access below the roles. */
  withRemove?: boolean;
  onChange: (value: RoleItem['value']) => void;
}) => {
  const { t } = useTranslation();
  const collection = useMemo(
    () =>
      createListCollection<RoleItem>({
        items: [
          ...ROLE_OPTIONS.map((option) => ({
            hintKey: option.hintKey,
            label: t(option.labelKey),
            value: option.value,
          })),
          ...(withRemove ? [{ label: t('widgets.gallery.sharing.removeAccess'), value: REMOVE_VALUE } as const] : []),
        ],
      }),
    [t, withRemove]
  );
  const selected = useMemo(() => [value], [value]);
  const handleValueChange = useCallback(
    (details: { value: string[] }) => {
      const [next] = details.value;
      if (next !== undefined) {
        onChange(next as RoleItem['value']);
      }
    },
    [onChange]
  );
  const renderItem = useCallback(
    (item: RoleItem) =>
      item.value === REMOVE_VALUE ? (
        <Text color="fg.error">{item.label}</Text>
      ) : (
        <Stack gap="0">
          <Text>{item.label}</Text>
          {item.hintKey ? (
            <Text color="fg.muted" fontSize="sm">
              {t(item.hintKey)}
            </Text>
          ) : null}
        </Stack>
      ),
    [t]
  );

  return (
    <Select
      aria-label={ariaLabel}
      collection={collection}
      disabled={disabled}
      flexShrink={0}
      groupBy={withRemove ? groupRoleItem : undefined}
      portalled={false}
      positioning={SELECT_POSITIONING}
      renderGroupLabel={renderNoGroupLabel}
      renderItem={renderItem}
      size="md"
      value={selected}
      w="8.5rem"
      onValueChange={handleValueChange}
    />
  );
};

const groupRoleItem = (item: RoleItem) => (item.value === REMOVE_VALUE ? 'remove' : 'roles');
const renderNoGroupLabel = () => null;

const GeneralAccessSection = ({ board }: { board: GalleryBoard }) => {
  const { t } = useTranslation();
  const { actions } = useGalleryWidget();
  const headingId = useId();
  const hintId = useId();
  const current = board.access?.generalAccess ?? 'restricted';
  const canEdit = canOnBoard(board, 'set_general_access');
  const owner = board.ownerName ?? t('widgets.gallery.boardAccess.deletedOwner');
  const describe = useCallback(
    (option: GalleryGeneralAccess) =>
      option === 'viewer'
        ? t('widgets.gallery.boardAccess.general.viewerDescription')
        : option === 'contributor'
          ? t('widgets.gallery.boardAccess.general.contributorDescription')
          : isOwnGalleryBoard(board)
            ? t('widgets.gallery.boardAccess.general.restrictedDescription')
            : t('widgets.gallery.boardAccess.general.restrictedDescriptionOther', { owner }),
    [board, owner, t]
  );
  const collection = useMemo(
    () =>
      createListCollection({
        items: GENERAL_ACCESS_OPTIONS.map((option) => ({ label: t(option.labelKey), value: option.value })),
      }),
    [t]
  );
  const selected = useMemo(() => [current], [current]);
  const handleValueChange = useCallback(
    (details: { value: string[] }) => {
      const next = GENERAL_ACCESS_OPTIONS.find((option) => option.value === details.value[0])?.value;
      if (next !== undefined && next !== current) {
        void actions.setBoardGeneralAccess(board.id, next);
      }
    },
    [actions, board.id, current]
  );
  const renderItem = useCallback(
    (item: { label: string; value: GalleryGeneralAccess }) => (
      <Stack gap="0">
        <Text>{item.label}</Text>
        <Text color="fg.muted" fontSize="sm" whiteSpace="normal">
          {describe(item.value)}
        </Text>
      </Stack>
    ),
    [describe]
  );
  const triggerProps = useMemo(() => ({ 'aria-describedby': hintId }), [hintId]);
  const currentLabel = t(GENERAL_ACCESS_OPTIONS.find((option) => option.value === current)!.labelKey);

  return (
    <Stack aria-labelledby={headingId} as="section" gap="1.5">
      <SectionHeading id={headingId}>{t('widgets.gallery.sharing.generalHeading')}</SectionHeading>
      {canEdit ? (
        <Select
          aria-label={t('widgets.gallery.boardAccess.general.label')}
          collection={collection}
          portalled={false}
          positioning={SELECT_POSITIONING}
          renderItem={renderItem}
          size="md"
          triggerProps={triggerProps}
          value={selected}
          w={GENERAL_ACCESS_WIDTH}
          onValueChange={handleValueChange}
        />
      ) : (
        <Text fontSize="md" fontWeight="500">
          {currentLabel}
        </Text>
      )}
      <Text color="fg.muted" fontSize="md" id={hintId}>
        {describe(current)}
      </Text>
      {current === 'contributor' ? (
        <HStack align="start" color="fg.warning" gap="1.5">
          <Icon as={TriangleAlertIcon} boxSize="3.5" flexShrink={0} mt="0.5" />
          <Text fontSize="md">{t('widgets.gallery.sharing.contributorWarning')}</Text>
        </HStack>
      ) : null}
    </Stack>
  );
};

const LeaveBoardButton = ({
  board,
  onLeave,
  onLeft,
  selfId,
}: {
  board: GalleryBoard;
  onLeave: (selfId: string) => Promise<boolean>;
  onLeft: () => void;
  selfId: string;
}) => {
  const { t } = useTranslation();
  const { notifications } = useGalleryUi();
  const [isConfirming, setIsConfirming] = useState(false);
  const open = useCallback(() => setIsConfirming(true), []);
  const close = useCallback(() => setIsConfirming(false), []);
  const owner = board.ownerName ?? t('widgets.gallery.boardAccess.deletedOwner');
  const handleConfirm = useCallback(async () => {
    if (await onLeave(selfId)) {
      notifications.add({ kind: 'success', title: t('widgets.gallery.sharing.left', { name: board.name }) });
      onLeft();
    }
  }, [board.name, notifications, onLeave, onLeft, selfId, t]);

  return (
    <>
      <Button colorPalette="red" size="lg" variant="outline" onClick={open}>
        <LogOutIcon />
        {t('widgets.gallery.sharing.leave')}
      </Button>
      <ConfirmDialog
        body={t('widgets.gallery.sharing.leaveBody', { owner })}
        confirmLabel={t('widgets.gallery.sharing.leave')}
        isOpen={isConfirming}
        title={t('widgets.gallery.sharing.leaveTitle', { name: board.name })}
        onClose={close}
        onConfirm={handleConfirm}
      />
    </>
  );
};

/** The person just picked replaces the picker that had focus; their Change button takes it. */
const focusOnMount = (node: HTMLButtonElement | null) => node?.focus();

const TransferStep = ({
  board,
  error,
  isSelfOwner,
  onBack,
  onDone,
  onTransfer,
  ownerName,
  view,
}: {
  board: GalleryBoard;
  error: string | null;
  isSelfOwner: boolean;
  onBack: () => void;
  onDone: () => void;
  onTransfer: (person: GalleryPerson) => Promise<boolean>;
  ownerName: string;
  view: GallerySharingView;
}) => {
  const { t } = useTranslation();
  const { notifications } = useGalleryUi();
  const [target, setTarget] = useState<GalleryPerson | null>(null);
  const [isPending, setIsPending] = useState(false);
  const consequencesId = useId();
  const clearTarget = useCallback(() => setTarget(null), []);
  const handleConfirm = useCallback(async () => {
    if (!target || isPending) {
      return;
    }
    setIsPending(true);
    const transferred = await onTransfer(target);
    setIsPending(false);
    if (transferred) {
      notifications.add({
        kind: 'success',
        title: t('widgets.gallery.sharing.transferred', { board: board.name, name: target.displayName }),
      });
      onDone();
    }
  }, [board.name, isPending, notifications, onDone, onTransfer, t, target]);
  const handleConfirmClick = useCallback(() => void handleConfirm(), [handleConfirm]);
  const name = target?.displayName ?? '';

  return (
    <>
      <Dialog.Body>
        <Stack gap="4">
          <Text fontSize="md">{t('widgets.gallery.sharing.transferIntro', { name: board.name })}</Text>
          {target ? (
            <HStack borderColor="border" borderRadius="l2" borderWidth="1px" gap="2.5" minW="0" px="2.5" py="2">
              <Avatar colorKey={target.userId} name={target.displayName} size="md" />
              <Stack flex="1" gap="0" minW="0">
                <Text fontSize="md" fontWeight="500" truncate>
                  {target.displayName}
                </Text>
                {target.email ? (
                  <Text color="fg.muted" fontSize="sm" truncate>
                    {target.email}
                  </Text>
                ) : null}
              </Stack>
              <Button ref={focusOnMount} disabled={isPending} size="md" variant="ghost" onClick={clearTarget}>
                {t('widgets.gallery.sharing.transferChange')}
              </Button>
            </HStack>
          ) : (
            <PeoplePicker
              aria-label={t('widgets.gallery.sharing.transferPick')}
              focusOnMount
              excludedIds={view.transferExcludedIds}
              excludedLabel={t('widgets.gallery.sharing.owner')}
              onSelect={setTarget}
            />
          )}
          {target ? (
            <Stack as="ul" gap="1" id={consequencesId} listStyleType="disc" ps="5">
              <Text as="li" fontSize="md">
                {t('widgets.gallery.sharing.transferOwner', { name })}
              </Text>
              {view.transferKeepsOwner ? (
                <Text as="li" fontSize="md">
                  {isSelfOwner
                    ? t('widgets.gallery.sharing.transferYouStay')
                    : t('widgets.gallery.sharing.transferOwnerStays', { owner: ownerName })}
                </Text>
              ) : null}
              {board.projectId !== null ? (
                <Text as="li" fontSize="md">
                  {t('widgets.gallery.sharing.transferProject', { name })}
                </Text>
              ) : null}
              <Text as="li" fontSize="md">
                {t('widgets.gallery.sharing.transferMedia')}
              </Text>
            </Stack>
          ) : null}
          {error ? (
            <Text color="fg.error" fontSize="md" role="alert">
              {error}
            </Text>
          ) : null}
        </Stack>
      </Dialog.Body>
      <Dialog.Footer>
        <Button disabled={isPending} variant="ghost" onClick={onBack}>
          {t('widgets.gallery.sharing.back')}
        </Button>
        <Button
          aria-describedby={target ? consequencesId : undefined}
          colorPalette="red"
          disabled={!target}
          loading={isPending}
          onClick={handleConfirmClick}
        >
          {t('widgets.gallery.sharing.transferConfirm')}
        </Button>
      </Dialog.Footer>
    </>
  );
};

const SectionHeading = ({
  children,
  id,
  ref,
}: {
  children: string;
  id: string;
  ref?: RefObject<HTMLHeadingElement | null>;
}) => (
  // Sections under the dialog's title. Focusable only by script: where focus goes when the row that held it is removed.
  <Text ref={ref} as="h3" color="fg" fontSize="md" fontWeight="600" id={id} tabIndex={ref ? -1 : undefined}>
    {children}
  </Text>
);
