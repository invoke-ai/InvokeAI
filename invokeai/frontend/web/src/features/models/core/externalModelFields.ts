import type { ExternalModelFormValues } from './schemas';
import type { ExternalModelCapabilities, ModelConfig, ModelRecordChanges, StarterModel } from './types';

import { externalModelSchema } from './schemas';

export type ExternalModelSettingsModel = Pick<
  ModelConfig,
  | 'capabilities'
  | 'default_settings'
  | 'definition_error'
  | 'definition_missing'
  | 'key'
  | 'locked_version'
  | 'name'
  | 'overridden_by'
  | 'provider_id'
  | 'provider_model_id'
  | 'source'
  | 'type'
>;

export const supportsExternalModelSettings = (model: Pick<ModelConfig, 'type'>): boolean =>
  model.type === 'external_image_generator';

/**
 * Whether the starter catalog manages the record's capabilities and defaults: the backend overlays the catalog entry
 * with the record's provider and model IDs on every response, whatever the record's `source`, so editing them would
 * not persist.
 */
export const isStarterManagedExternalModel = (
  model: Pick<ExternalModelSettingsModel, 'provider_id' | 'provider_model_id'>,
  starters: readonly Pick<StarterModel, 'source'>[]
): boolean => {
  const source = `external://${model.provider_id ?? ''}/${model.provider_model_id ?? ''}`;

  return starters.some((starter) => starter.source === source);
};

/** Providers whose models can be used: a key is set, or the provider needs none. */
export const getConfiguredExternalProviderIds = (
  configs: readonly { api_key_configured: boolean; provider_id: string; requires_api_key: boolean }[] | null
): ReadonlySet<string> =>
  new Set(
    (configs ?? [])
      .filter((config) => config.api_key_configured || !config.requires_api_key)
      .map((config) => config.provider_id)
  );

const toOptionalInteger = (value: number | null | undefined): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** The editor's flat values for a record: what a draft of the external surface is a difference from. */
export const toExternalModelValues = (model: ExternalModelSettingsModel): ExternalModelFormValues => {
  const capabilities = model.capabilities ?? {};
  const modes = new Set(capabilities.modes ?? ['txt2img']);

  return {
    defaultHeight: toOptionalInteger(model.default_settings?.height),
    defaultNumImages: toOptionalInteger(model.default_settings?.num_images),
    defaultWidth: toOptionalInteger(model.default_settings?.width),
    maxImageHeight: toOptionalInteger(capabilities.max_image_size?.height),
    maxImageWidth: toOptionalInteger(capabilities.max_image_size?.width),
    maxImagesPerRequest: toOptionalInteger(capabilities.max_images_per_request),
    maxReferenceImages: toOptionalInteger(capabilities.max_reference_images),
    modeImg2img: modes.has('img2img'),
    modeInpaint: modes.has('inpaint'),
    modeTxt2img: modes.has('txt2img'),
    providerId: model.provider_id ?? '',
    providerModelId: model.provider_model_id ?? '',
    supportsNegativePrompt: capabilities.supports_negative_prompt === true,
    supportsReferenceImages: capabilities.supports_reference_images === true,
    supportsSeed: capabilities.supports_seed === true,
  };
};

/**
 * The PATCH body for saved values. The backend replaces `capabilities` as a whole, so the fields this editor does not
 * show (aspect-ratio tables, presets, mask format) are carried over from the current record.
 */
export const toExternalModelChanges = (
  values: ExternalModelFormValues,
  model: ExternalModelSettingsModel
): Pick<ModelRecordChanges, 'capabilities' | 'default_settings' | 'provider_id' | 'provider_model_id'> => {
  const capabilities: ExternalModelCapabilities = {
    ...model.capabilities,
    max_image_size:
      values.maxImageWidth !== null && values.maxImageHeight !== null
        ? { height: values.maxImageHeight, width: values.maxImageWidth }
        : null,
    max_images_per_request: values.maxImagesPerRequest,
    max_reference_images: values.maxReferenceImages,
    modes: [
      ...(values.modeTxt2img ? (['txt2img'] as const) : []),
      ...(values.modeImg2img ? (['img2img'] as const) : []),
      ...(values.modeInpaint ? (['inpaint'] as const) : []),
    ],
    supports_negative_prompt: values.supportsNegativePrompt,
    supports_reference_images: values.supportsReferenceImages,
    supports_seed: values.supportsSeed,
  };
  // Steps, guidance and strength have no editor fields, and a PATCH replaces the whole object.
  const defaults = {
    ...model.default_settings,
    height: values.defaultHeight,
    num_images: values.defaultNumImages,
    width: values.defaultWidth,
  };
  const hasDefaults = Object.values(defaults).some((value) => value !== null && value !== undefined);

  return {
    capabilities,
    default_settings: hasDefaults ? defaults : null,
    provider_id: values.providerId.trim(),
    provider_model_id: values.providerModelId.trim(),
  };
};

export interface ExternalModelValidationIssue {
  /** The field to mark invalid; a missing mode names the first mode flag, which stands for the whole group. */
  field: keyof ExternalModelFormValues;
  message: string;
}

/** The first schema issue, with its message shown as is like the other record editors' messages. */
export const validateExternalModel = (values: ExternalModelFormValues): ExternalModelValidationIssue | null => {
  const result = externalModelSchema.safeParse(values);
  const issue = result.success ? undefined : result.error.issues[0];

  if (issue === undefined) {
    return null;
  }

  // Every schema issue names one of the form's own keys.
  return { field: issue.path[0] as keyof ExternalModelFormValues, message: issue.message };
};
