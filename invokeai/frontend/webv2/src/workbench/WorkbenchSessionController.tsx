import { getStarterGenerateSettings } from '@features/generation/settings';
import { getModelsSnapshot, getStartersSnapshot, resolveStarterPreset } from '@features/models';
import { useMountEffect } from '@platform/react/useMountEffect';
import { areArraysEqual } from '@platform/state/selectors';
import { useNavigate } from '@tanstack/react-router';
import { resolveLaunchpadIntent } from '@workbench/launchpad/intents';
import { useTranslation } from 'react-i18next';

import type { WorkbenchSearch } from './projects/session';

import { describeRefusedProject } from './projects/projectLoadRefusal';
import {
  useWorkbenchCommands,
  useWorkbenchHasHydrated,
  useWorkbenchPersistenceService,
  useWorkbenchSelector,
} from './WorkbenchContext';

const HydratedSessionController = ({ search }: { search: WorkbenchSearch }) => {
  const commands = useWorkbenchCommands();
  const navigate = useNavigate();
  const persistence = useWorkbenchPersistenceService();
  const projectIds = useWorkbenchSelector((snapshot) => snapshot.projects.map((project) => project.id), areArraysEqual);
  const { t } = useTranslation();

  useMountEffect(() => {
    if (search.new === true) {
      // Apply the draft intent before stripping it from search so it runs exactly once.
      const intent = resolveLaunchpadIntent(search.intent);

      if (intent) {
        commands.layout.applyPreset(intent.presetId);
        commands.generation.setSource(intent.sourceId);
        if (intent.id === 'generate' && search.starter) {
          const { models, modelsByKey } = getModelsSnapshot();
          const preset = resolveStarterPreset(search.starter, getStartersSnapshot().response, modelsByKey);
          const settings = preset && getStarterGenerateSettings(preset, models);
          if (settings) {
            commands.generation.setSettings(settings);
          } else {
            commands.notifications.add({
              kind: 'error',
              title: t('models.launchpad.catalogUnavailable'),
              titleKey: 'models.launchpad.catalogUnavailable',
              message: t('models.launchpad.cannotApply'),
              messageKey: 'models.launchpad.cannotApply',
            });
          }
        }
      }

      void navigate({ replace: true, search: {}, to: '/app' });
      return;
    }

    const requestedProjectId = search.project;
    if (!requestedProjectId) {
      return;
    }

    if (projectIds.includes(requestedProjectId)) {
      commands.projects.switchTo(requestedProjectId);
      // The link is a one-time open request. Keeping it would override later project selections (including a new
      // project) on reload.
      void navigate({ replace: true, search: {}, to: '/app' });
      return;
    }

    let isCancelled = false;
    void persistence.hydrateProjectFromServer(requestedProjectId).then((result) => {
      if (isCancelled) {
        return;
      }

      if (result.status === 'loaded') {
        commands.projects.open(result.project);
        void navigate({ replace: true, search: {}, to: '/app' });
      } else if (result.status === 'refused') {
        commands.notifications.add({ kind: 'error', ...describeRefusedProject(result.refused, t) });
      } else {
        commands.notifications.add({
          kind: 'info',
          message: 'The linked project does not exist on this account. It may have been deleted.',
          messageKey: 'projects.notFoundDescription',
          title: 'Project not found',
          titleKey: 'projects.notFound',
        });
      }
    });

    return () => {
      isCancelled = true;
    };
  });

  return null;
};

/** Key search-dependent hydration lifecycles to cancel stale asynchronous loads. */
export const WorkbenchSessionController = ({ search }: { search: WorkbenchSearch }) => {
  const hasHydrated = useWorkbenchHasHydrated();

  if (!hasHydrated) {
    return null;
  }

  return (
    <HydratedSessionController
      key={`${search.new === true}:${search.project ?? ''}:${search.intent ?? ''}:${search.starter ?? ''}`}
      search={search}
    />
  );
};
