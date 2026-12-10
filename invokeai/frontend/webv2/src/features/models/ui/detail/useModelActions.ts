import type { ModelConfig, ModelRecordChanges } from '@features/models/core/types';

import {
  convertModelToDiffusers,
  deleteModel,
  fetchModelImage,
  installModel,
  reidentifyModel,
} from '@features/models/data/api';
import { getAccessTokenForSource } from '@features/models/data/apiKeys';
import { addInstallJob } from '@features/models/data/installsStore';
import { markCoverImageChanged, removeModelsFromStore, replaceModelInStore } from '@features/models/data/modelsStore';
import { refreshStartersIfLoaded } from '@features/models/data/startersStore';
import { openInstallQueue, pruneModelsUiKeys } from '@features/models/ui/uiStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { getErrorMessage, useScopedAction } from '@platform/react/useScopedAction';
import {
  type AccountScope,
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

const inFlightRedownloadsByScope = new WeakMap<AccountScope, Set<string>>();

export const getInFlightRedownloads = (owner: AccountScope): Set<string> => {
  let keys = inFlightRedownloadsByScope.get(owner);

  if (!keys) {
    keys = new Set<string>();
    inFlightRedownloadsByScope.set(owner, keys);
  }

  return keys;
};

/** Share lifecycle actions and notifications across surfaces; callers own confirmation UI. */
type ModelActionTarget = Pick<ModelConfig, 'key' | 'name'>;
export type RedownloadModelTarget = Pick<
  ModelConfig,
  'description' | 'key' | 'name' | 'source' | 'source_url' | 'source_urls'
>;

export const buildRedownloadConfig = (model: RedownloadModelTarget): ModelRecordChanges => {
  const config: ModelRecordChanges = { name: model.name };

  if (model.description !== undefined) {
    config.description = model.description;
  }
  if (model.source_url !== undefined) {
    config.source_url = model.source_url;
  }
  if (model.source_urls?.length) {
    config.source_urls = [...model.source_urls];
  }

  return config;
};

export const useModelActions = () => {
  const { t } = useTranslation();
  const notify = useNotify();
  // Use independent action guards so a slow conversion cannot swallow a delete.
  const { run: runRemove } = useScopedAction();
  const { run: runConvert } = useScopedAction();
  const { run: runReidentify } = useScopedAction();
  const { run: runFetchPreviewImage } = useScopedAction();

  const remove = useCallback(
    (model: ModelActionTarget) =>
      runRemove(
        async (owner) => {
          await deleteModel(model.key, owner.signal);

          assertAccountScopeCurrent(owner);
          // The relationships store prunes itself off this library change.
          removeModelsFromStore([model.key]);
          pruneModelsUiKeys([model.key]);
          // A deleted starter must lose its "Installed" badge in Add Models.
          refreshStartersIfLoaded();
          notify.success(t('models.modelDeleted'), model.name);
        },
        (message) => notify.error(t('models.deleteFailed'), message)
      ),
    [notify, runRemove, t]
  );

  const convert = useCallback(
    (model: ModelActionTarget) =>
      runConvert(
        async (owner) => {
          const converted = await convertModelToDiffusers(model.key, owner.signal);

          assertAccountScopeCurrent(owner);
          replaceModelInStore(converted);
          notify.success(t('models.convertedToDiffusers'), model.name);
        },
        (message) => notify.error(t('models.conversionFailed'), message)
      ),
    [notify, runConvert, t]
  );

  const reidentify = useCallback(
    (model: ModelActionTarget) =>
      runReidentify(
        async (owner) => {
          const identified = await reidentifyModel(model.key, owner.signal);

          assertAccountScopeCurrent(owner);
          replaceModelInStore(identified);
          notify.success(t('models.modelReidentified'), model.name);
        },
        (message) => notify.error(t('models.reidentifyFailed'), message)
      ),
    [notify, runReidentify, t]
  );

  const redownload = useCallback(
    async (model: RedownloadModelTarget): Promise<boolean> => {
      const owner = captureAccountScope();
      const inFlight = getInFlightRedownloads(owner);

      if (inFlight.has(model.key)) {
        return false;
      }

      inFlight.add(model.key);

      try {
        const source = model.source.trim();
        const config = buildRedownloadConfig(model);

        await deleteModel(model.key, owner.signal);

        assertAccountScopeCurrent(owner);
        removeModelsFromStore([model.key]);
        pruneModelsUiKeys([model.key]);
        refreshStartersIfLoaded();

        const job = await installModel(
          {
            accessToken: getAccessTokenForSource(source),
            config,
            source,
          },
          owner.signal
        );

        assertAccountScopeCurrent(owner);
        addInstallJob(job);
        openInstallQueue();
        notify.success(t('models.redownloadQueued'), model.name);

        return isAccountScopeCurrent(owner);
      } catch (error) {
        if (isAccountScopeCurrent(owner)) {
          notify.error(t('models.redownloadFailed'), getErrorMessage(error));
        }

        return false;
      } finally {
        inFlight.delete(model.key);
      }
    },
    [notify, t]
  );

  const fetchPreviewImage = useCallback(
    (model: Pick<ModelConfig, 'key' | 'name' | 'source' | 'source_url'>) =>
      runFetchPreviewImage(
        async (owner) => {
          const tokenSource = model.source_url || model.source;
          await fetchModelImage(model.key, getAccessTokenForSource(tokenSource), owner.signal);

          assertAccountScopeCurrent(owner);
          markCoverImageChanged(model.key, true);
          notify.success(t('models.previewImageFetched'), model.name);
        },
        (message) => notify.error(t('models.fetchPreviewImageFailed'), message)
      ),
    [notify, runFetchPreviewImage, t]
  );

  return { convert, fetchPreviewImage, redownload, reidentify, remove };
};
