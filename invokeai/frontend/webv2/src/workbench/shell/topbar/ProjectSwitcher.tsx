import type { Project } from '@workbench/projectContracts';
import type { DeleteProjectBoards } from '@workbench/projects/api';
import type { ProjectSummary } from '@workbench/projects/library';
import type { ProjectSyncAttention } from '@workbench/projects/syncStore';
import type { WorkbenchSnapshot } from '@workbench/workbenchStore';
import type { MouseEvent } from 'react';

import { HStack, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { flushGenerateDrafts } from '@features/generation/react';
import { useModelLoads } from '@features/models';
import { getProjectQueueIndicatorState } from '@features/queue/contracts';
import { useQueueItemProgress } from '@features/queue/react';
import { canCopyText, copyText } from '@platform/browser/clipboard';
import { Button } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { MenuContent, MenuHeadingGroup, MenuItem } from '@platform/ui/Menu';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { RenameDialog } from '@platform/ui/RenameDialog';
import { toaster } from '@platform/ui/toaster';
import { QueueCircularProgress } from '@workbench/components/QueueProgressIndicator';
import { formatRelativeTime } from '@workbench/launchpad/formatRelativeTime';
import { refreshProjectLibrary, renameLibraryProject, useProjectLibrarySelector } from '@workbench/projects/library';
import { useProjectSyncAttention } from '@workbench/projects/syncStore';
import { useProjectActions } from '@workbench/projects/useProjectActions';
import { useExportOpenProject } from '@workbench/projects/useProjectFileActions';
import { areInstanceIdListsEqual } from '@workbench/shell/useMountedInstanceIds';
import { useNotify } from '@workbench/useNotify';
import {
  useActiveProjectSelector,
  useWorkbenchCommands,
  useWorkbenchQueries,
  useWorkbenchSelector,
} from '@workbench/WorkbenchContext';
import {
  CheckIcon,
  CopyIcon,
  FileDownIcon,
  FolderIcon,
  FolderOpenIcon,
  PencilIcon,
  PlusIcon,
  Trash2Icon,
  TriangleAlertIcon,
  XIcon,
} from 'lucide-react';
import { lazy, Suspense, useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { projectSwitcherStore, setProjectSwitcherOpen } from './projectSwitcherStore';
import { HIDE_BELOW_PROJECT_NAME_WIDTH } from './topbarBreakpoints';
import { TopbarMenuChevron } from './TopbarMenuChevron';

// The dialog reads the gallery's board query, and this host sits in a boot graph the performance gates pin by source
// file, so even a shared three-line wrapper module would register as growth. Loaded the first time a delete is asked
// for.
const LazyDeleteProjectDialog = lazy(() =>
  import('@workbench/projects/components/DeleteProjectDialog').then((module) => ({
    default: module.DeleteProjectDialog,
  }))
);
// The project list's virtualized rows are not boot code either; loaded the first time Open Project is asked for.
const LazyOpenProjectDialog = lazy(() =>
  import('@workbench/projects/components/OpenProjectDialog').then((module) => ({
    default: module.OpenProjectDialog,
  }))
);
// Modal from the request onward: while the dialog's module is still on its way, shortcuts must already be off.
const PENDING_DIALOG = <Dialog.Pending />;

const MENU_POSITIONING = { placement: 'bottom-start' } as const;
const RECENT_PROJECT_LIMIT = 5;

export const ProjectSwitcher = () => {
  const { t } = useTranslation();
  const activeProjectId = useActiveProjectSelector((project) => project.id);
  const activeProjectName = useActiveProjectSelector((project) => project.name);
  // The closed trigger needs only which projects are open; the menu body reads the rest while it is mounted.
  const openProjectIds = useWorkbenchSelector(selectOpenProjectIds, areInstanceIdListsEqual);
  const syncAttention = useProjectSyncAttention();
  const queries = useWorkbenchQueries();
  const { projects } = useWorkbenchCommands();
  const { closeProject, deleteProject, openProject } = useProjectActions();
  const startExport = useExportOpenProject();
  const notify = useNotify();
  const triggerRef = useRef<HTMLButtonElement>(null);
  const returnFocus = useCallback(() => triggerRef.current, []);
  const [renameTarget, setRenameTarget] = useState<{ id: string; name: string } | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<{ id: string; name: string } | null>(null);
  // Once mounted a dialog stays, so its close animation and the lazy chunk are paid for once.
  const [hasRequestedDelete, setHasRequestedDelete] = useState(false);
  const [hasRequestedOpenDialog, setHasRequestedOpenDialog] = useState(false);
  const [isOpenDialogVisible, setIsOpenDialogVisible] = useState(false);

  const isMenuOpen = projectSwitcherStore.useSelector((snapshot) => snapshot.isOpen);
  const handleMenuOpenChange = useCallback((event: { open: boolean }) => {
    setProjectSwitcherOpen(event.open);

    if (event.open) {
      void refreshProjectLibrary();
    }
  }, []);

  // Right-click opens the same dropdown: the trigger IS this control's context.
  const handleTriggerContextMenu = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      event.preventDefault();
      handleMenuOpenChange({ open: true });
    },
    [handleMenuOpenChange]
  );

  const getProject = useCallback((projectId: string): Project | null => queries.getProject(projectId), [queries]);

  const createProject = useCallback(() => {
    projects.create();
  }, [projects]);
  const showOpenDialog = useCallback(() => {
    setHasRequestedOpenDialog(true);
    setIsOpenDialogVisible(true);
  }, []);
  const hideOpenDialog = useCallback(() => setIsOpenDialogVisible(false), []);
  const closeRenameDialog = useCallback(() => setRenameTarget(null), []);
  const closeDeleteDialog = useCallback(() => setDeleteTarget(null), []);
  // Through the library, not the bare store command: the library path flushes an open project immediately, which is
  // what renames its board on the server.
  const renameProject = useCallback(
    async (name: string) => {
      if (!renameTarget) {
        return;
      }

      try {
        await renameLibraryProject(renameTarget.id, name);
      } catch (error) {
        toaster.create({
          description: error instanceof Error ? error.message : undefined,
          title: t('projects.renameFailed'),
          type: 'error',
        });
        // The rename dialog stays open on a rejection, so the user keeps their input.
        throw error;
      }
    },
    [renameTarget, t]
  );
  const confirmDeleteProject = useCallback(
    async (boards: DeleteProjectBoards) => {
      const project = deleteTarget ? getProject(deleteTarget.id) : null;

      if (project) {
        await deleteProject(project, boards);
      }
    },
    [deleteProject, deleteTarget, getProject]
  );
  const renameActiveProject = useCallback(
    () => setRenameTarget({ id: activeProjectId, name: activeProjectName }),
    [activeProjectId, activeProjectName]
  );
  const deleteActiveProject = useCallback(() => {
    setHasRequestedDelete(true);
    setDeleteTarget({ id: activeProjectId, name: activeProjectName });
  }, [activeProjectId, activeProjectName]);
  const copyActiveProjectId = useCallback(() => {
    copyText(activeProjectId).then(
      () => notify.success(t('topbar.project.idCopied')),
      () => notify.error(t('common.couldNotCopy'), t('common.clipboardBlocked'))
    );
  }, [activeProjectId, notify, t]);
  const exportActiveProject = useCallback(() => {
    flushGenerateDrafts();

    const project = getProject(activeProjectId);

    if (!project) {
      return;
    }

    // Use the reporter for export progress and failures, including connection loss and archive limits.
    startExport(project);
  }, [activeProjectId, getProject, startExport]);
  const closeActiveProject = useCallback(() => {
    const project = getProject(activeProjectId);

    if (project) {
      closeProject(project);
    }
  }, [activeProjectId, closeProject, getProject]);
  const selectOpenProject = useCallback(
    (event: { value: string }) => {
      const project = getProject(event.value);

      if (project) {
        void openProject(project.id, project.name);
      }
    },
    [getProject, openProject]
  );

  const hasProjectNeedingAttention = openProjectIds.some((projectId) => syncAttention[projectId] !== undefined);

  return (
    <>
      <Menu.Root
        lazyMount
        open={isMenuOpen}
        positioning={MENU_POSITIONING}
        unmountOnExit
        onOpenChange={handleMenuOpenChange}
      >
        {/* This labeled trigger supplies its own name; wrapping it with Tooltip would lose the menu anchor ref. */}
        <Menu.Trigger asChild>
          <Button
            ref={triggerRef}
            aria-label={t(
              hasProjectNeedingAttention
                ? 'topbar.projectSwitcher.triggerNeedsAttention'
                : 'topbar.projectSwitcher.trigger',
              { name: activeProjectName }
            )}
            className="group"
            px="2"
            size="lg"
            variant="ghost"
            onContextMenu={handleTriggerContextMenu}
          >
            <Icon as={isMenuOpen ? FolderOpenIcon : FolderIcon} boxSize="4" flexShrink={0} />
            <MiddleTruncate css={HIDE_BELOW_PROJECT_NAME_WIDTH} fontWeight="500" minW="0" text={activeProjectName} />
            {hasProjectNeedingAttention ? (
              <Icon as={TriangleAlertIcon} boxSize="3.5" color="fg.warning" flexShrink={0} />
            ) : null}
            <TopbarMenuChevron />
          </Button>
        </Menu.Trigger>
        <Portal>
          <Menu.Positioner>
            <MenuContent maxW="22rem" minW="18rem">
              <MenuHeadingGroup label={activeProjectName}>
                <Menu.Item value="rename-project" onClick={renameActiveProject}>
                  <Icon as={PencilIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('projects.renameWithEllipsis')}</Menu.ItemText>
                </Menu.Item>
                <MenuItem
                  unavailableReason={canCopyText() ? undefined : t('common.copyUnavailable')}
                  value="copy-project-id"
                  onClick={copyActiveProjectId}
                >
                  <Icon as={CopyIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('topbar.project.copyId')}</Menu.ItemText>
                </MenuItem>
                <Menu.Item value="export-project" onClick={exportActiveProject}>
                  <Icon as={FileDownIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('common.export')}</Menu.ItemText>
                </Menu.Item>
                <Menu.Item value="close-project" onClick={closeActiveProject}>
                  <Icon as={XIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('common.close')}</Menu.ItemText>
                </Menu.Item>
                <Menu.Item data-danger="" value="delete-project" onClick={deleteActiveProject}>
                  <Icon as={Trash2Icon} boxSize="3.5" />
                  <Menu.ItemText>{t('projects.deleteProjectWithEllipsis')}</Menu.ItemText>
                </Menu.Item>
              </MenuHeadingGroup>

              <ProjectSwitcherProjectGroups
                activeProjectId={activeProjectId}
                syncAttention={syncAttention}
                onOpenRecent={openProject}
                onSelectOpen={selectOpenProject}
              />

              <Menu.Separator />
              <Menu.Item value="new-project" onClick={createProject}>
                <Icon as={PlusIcon} boxSize="3.5" />
                <Menu.ItemText>{t('projects.newProject')}</Menu.ItemText>
              </Menu.Item>
              <Menu.Item value="open-project" onClick={showOpenDialog}>
                <Icon as={FolderOpenIcon} boxSize="3.5" />
                <Menu.ItemText>{t('projects.openProject')}</Menu.ItemText>
              </Menu.Item>
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>

      <RenameDialog
        finalFocusEl={returnFocus}
        initialName={renameTarget?.name ?? ''}
        isOpen={renameTarget !== null}
        label={t('projects.renameProjectNameLabel')}
        submitLabel={t('common.rename')}
        title={t('projects.renameProject')}
        onClose={closeRenameDialog}
        onSubmit={renameProject}
      />
      {hasRequestedDelete ? (
        <Suspense fallback={deleteTarget !== null ? PENDING_DIALOG : null}>
          <LazyDeleteProjectDialog
            body={t('projects.deleteProjectTabBody', { name: deleteTarget?.name ?? '' })}
            isOpen={deleteTarget !== null}
            projectId={deleteTarget?.id ?? null}
            onClose={closeDeleteDialog}
            onConfirm={confirmDeleteProject}
          />
        </Suspense>
      ) : null}
      {hasRequestedOpenDialog ? (
        <Suspense fallback={isOpenDialogVisible ? PENDING_DIALOG : null}>
          <LazyOpenProjectDialog isOpen={isOpenDialogVisible} onClose={hideOpenDialog} />
        </Suspense>
      ) : null}
    </>
  );
};

const selectOpenProjectIds = (snapshot: WorkbenchSnapshot): string[] => snapshot.projects.map((project) => project.id);

/** Open and recent projects; mounted only with the menu, since every project edit and model load changes them. */
const ProjectSwitcherProjectGroups = ({
  activeProjectId,
  onOpenRecent,
  onSelectOpen,
  syncAttention,
}: {
  activeProjectId: string;
  syncAttention: Readonly<Record<string, ProjectSyncAttention>>;
  onOpenRecent: (projectId: string, name: string) => Promise<void>;
  onSelectOpen: (event: { value: string }) => void;
}) => {
  const { t } = useTranslation();
  const openProjects = useWorkbenchSelector((snapshot) => snapshot.projects);
  const librarySummaries = useProjectLibrarySelector((snapshot) => snapshot.summaries);
  const backendConnectionStatus = useWorkbenchSelector((snapshot) => snapshot.backendConnection.status);
  const modelLoads = useModelLoads();
  const openProjectIds = new Set(openProjects.map((project) => project.id));
  const recentSummaries = librarySummaries
    .filter((project) => !openProjectIds.has(project.id))
    .slice(0, RECENT_PROJECT_LIMIT);

  return (
    <>
      <Menu.Separator />
      <Menu.RadioItemGroup value={activeProjectId} onValueChange={onSelectOpen}>
        <Menu.ItemGroupLabel>{t('projects.openProjects')}</Menu.ItemGroupLabel>
        {openProjects.map((project) => (
          <OpenProjectRow
            key={project.id}
            backendConnectionStatus={backendConnectionStatus}
            loadingModelsCount={modelLoads.length}
            needsAttention={syncAttention[project.id] !== undefined}
            project={project}
          />
        ))}
      </Menu.RadioItemGroup>

      {recentSummaries.length > 0 ? (
        <>
          <Menu.Separator />
          <Menu.ItemGroup>
            <Menu.ItemGroupLabel>{t('common.recent')}</Menu.ItemGroupLabel>
            {recentSummaries.map((summary) => (
              <RecentProjectRow key={summary.id} summary={summary} onOpen={onOpenRecent} />
            ))}
          </Menu.ItemGroup>
        </>
      ) : null}
    </>
  );
};

const OpenProjectRow = ({
  backendConnectionStatus,
  loadingModelsCount,
  needsAttention,
  project,
}: {
  backendConnectionStatus: string;
  loadingModelsCount: number;
  /** The project cannot sync until the user resolves a conflict or schema refusal in it. */
  needsAttention: boolean;
  project: Project;
}) => {
  const { t } = useTranslation();
  const baseState = getProjectQueueIndicatorState({
    isConnected: backendConnectionStatus === 'connected',
    loadingModelsCount,
    progress: null,
    queueItems: project.queue.items,
  });
  const progress = useQueueItemProgress(baseState.runningQueueItemId ?? '');
  const { progressState } = getProjectQueueIndicatorState({
    isConnected: backendConnectionStatus === 'connected',
    loadingModelsCount,
    progress,
    queueItems: project.queue.items,
  });
  return (
    <Menu.RadioItem value={project.id}>
      <Menu.ItemIndicator color="accent.fg">
        <Icon as={CheckIcon} boxSize="3.5" />
      </Menu.ItemIndicator>
      <Menu.ItemText flex="1" minW="0">
        <MiddleTruncate as="span" text={project.name} />
      </Menu.ItemText>
      {needsAttention ? (
        <HStack color="fg.warning" flexShrink={0} fontSize="xs" gap="1">
          <Icon as={TriangleAlertIcon} boxSize="3" />
          <Text as="span">{t('projects.needsAttention')}</Text>
        </HStack>
      ) : null}
      <QueueCircularProgress state={progressState} />
    </Menu.RadioItem>
  );
};

const RecentProjectRow = ({
  onOpen,
  summary,
}: {
  summary: ProjectSummary;
  onOpen: (projectId: string, name: string) => Promise<void>;
}) => {
  const { t } = useTranslation();
  const handleSelect = useCallback(() => void onOpen(summary.id, summary.name), [onOpen, summary]);

  return (
    <Menu.Item value={summary.id} onClick={handleSelect}>
      <Menu.ItemText flex="1" minW="0">
        <MiddleTruncate as="span" text={summary.name} />
      </Menu.ItemText>
      <Text color="fg.subtle" flexShrink={0} fontSize="xs">
        {t('projects.editedRelative', { time: formatRelativeTime(summary.updatedAt) })}
      </Text>
    </Menu.Item>
  );
};
