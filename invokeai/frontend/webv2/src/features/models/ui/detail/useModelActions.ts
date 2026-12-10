import type { ModelConfig, ModelRecordChanges } from '@features/models/core/types';

import { convertModelToDiffusers, deleteModel, installModel, reidentifyModel } from '@features/models/data/api';
import { getAccessTokenForSource } from '@features/models/data/apiKeys';
import { addInstallJob } from '@features/models/data/installsStore';
import { removeModelsFromStore, replaceModelInStore } from '@features/models/data/modelsStore';
import { refreshStartersIfLoaded } from '@features/models/data/startersStore';
import { openInstallQueue, pruneModelsUiKeys } from '@features/models/ui/uiStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { useScopedAction } from '@platform/react/useScopedAction';
import { assertAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

/** Share lifecycle actions and notifications across surfaces; callers own confirmation UI. */
type ModelActionTarget = Pick<ModelConfig, 'key' | 'name'>;
type RedownloadModelTarget = Pick<
  ModelConfig,
  'description' | 'key' | 'name' | 'source' | 'source_url' | 'source_urls'
>;

export const useModelActions = () => {
  const { t } = useTranslation();
  const notify = useNotify();
  // Use independent action guards so a slow conversion cannot swallow a delete.
  const { run: runRemove } = useScopedAction();
  const { run: runConvert } = useScopedAction();
  const { run: runReidentify } = useScopedAction();
  const { run: runRedownload } = useScopedAction();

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
    (model: RedownloadModelTarget) =>
      runRedownload(
        async (owner) => {
          const source = model.source.trim();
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
        },
        (message) => notify.error(t('models.redownloadFailed'), message)
      ),
    [notify, runRedownload, t]
  );

  return { convert, redownload, reidentify, remove };
};
