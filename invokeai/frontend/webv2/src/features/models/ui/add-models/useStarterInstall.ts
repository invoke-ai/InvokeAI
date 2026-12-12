import type { StarterBuild, StarterModel } from '@features/models/core/types';

import {
  getInstallJobSourceString,
  getInstallsSnapshot,
  isActiveInstallStatus,
  useInstallsSelector,
} from '@features/models/data/installsStore';
import { isStarterPlanCurrent, useStartersSelector } from '@features/models/data/startersStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import {
  captureAccountScope,
  isAccountScopeCurrent,
  registerAccountOwnedResource,
} from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { getPlanInstallSources } from './starterModelInstallSources';
import { useInstallActions } from './useInstallActions';

// Home and the catalog can both submit a plan. Reserve all its sources before the first sequential POST.
const pending = createExternalStore<ReadonlySet<string>>(new Set());
registerAccountOwnedResource({ name: 'starter-install-plans', clear: () => pending.setSnapshot(new Set()) });

const inFlight = (jobs: ReturnType<typeof getInstallsSnapshot>['jobs'], reserved: ReadonlySet<string>) => {
  const sources = new Set(reserved);
  for (const job of jobs) {
    if (isActiveInstallStatus(job.status) || job.status === 'paused') {
      sources.add(getInstallJobSourceString(job));
    }
  }
  return sources;
};

export const isInstalling = (build: StarterBuild, sources: ReadonlySet<string>) =>
  build.files.some((file) => !file.installed_key && sources.has(file.source));

export const useStarterInstall = (bySource: ReadonlyMap<string, StarterModel>) => {
  const { t } = useTranslation();
  const notify = useNotify();
  const { installMany } = useInstallActions();
  const revision = useStartersSelector((snapshot) => snapshot.revision);
  const current = useStartersSelector((snapshot) => snapshot.isCurrent);
  const jobs = useInstallsSelector((snapshot) => snapshot.jobs);
  const reserved = pending.useSnapshot();
  const active = useMemo(() => inFlight(jobs, reserved), [jobs, reserved]);
  const install = useCallback(
    async (build: StarterBuild, fp8 = false) => {
      if (!isStarterPlanCurrent(revision)) {
        return;
      }
      const owner = captureAccountScope();
      const requests = getPlanInstallSources(build, bySource, fp8);
      if (!requests) {
        notify.error(t('models.starter.unavailable'));
        return;
      }
      if (!requests.length || isInstalling(build, inFlight(getInstallsSnapshot().jobs, pending.getSnapshot()))) {
        return;
      }
      pending.setSnapshot(new Set([...pending.getSnapshot(), ...requests.map((request) => request.source)]));
      try {
        const count = await installMany(requests);
        if (count && isAccountScopeCurrent(owner)) {
          notify.success(
            t('models.modelInstallQueued'),
            t('models.starter.queued', { count, name: bySource.get(build.source)?.name })
          );
        }
      } finally {
        if (isAccountScopeCurrent(owner)) {
          const next = new Set(pending.getSnapshot());
          for (const request of requests) {
            next.delete(request.source);
          }
          pending.setSnapshot(next);
        }
      }
    },
    [bySource, installMany, notify, revision, t]
  );
  return { active, install, current, revision };
};
