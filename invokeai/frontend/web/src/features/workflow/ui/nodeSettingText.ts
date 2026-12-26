import type { NodeSettingName } from '@features/workflow/utility';
import type { TFunction } from 'i18next';

import { isInvertedNodeSetting } from '@features/workflow/utility';

export const getNodeSettingLabel = (t: TFunction, name: NodeSettingName): string =>
  t(isInvertedNodeSetting(name) ? 'nodes.saveToGallery' : 'nodes.useCache');

/** Save to Gallery is carried by the inverse flag, so what a connection must send is spelled out; null where plain. */
export const getNodeSettingConnectionHint = (t: TFunction, name: NodeSettingName): string | null =>
  isInvertedNodeSetting(name) ? t('nodes.saveToGalleryInverted') : null;
