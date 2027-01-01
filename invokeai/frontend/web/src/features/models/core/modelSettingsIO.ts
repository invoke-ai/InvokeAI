import type { ModelConfig } from './types';

/** Keep JSON settings compatible with legacy exports; pure validation partitions imports while UI owns transport. */

export const sanitizeFilename = (name: string): string => name.replace(/[<>:"/\\|?*]/g, '_');

export const isSafeUrl = (url: string): boolean => url.startsWith('https://') || url.startsWith('http://');

// Mirrors the backend SourceURL pattern so an import the server would reject fails before any field is applied.
const SOURCE_LINK_PATTERN = /^https?:\/\/[^\s/?#]+(?:[/?#]\S*)?$/;

export const isImageDataUrl = (value: string): boolean => /^data:image\/[a-zA-Z0-9.+-]+;base64,/.test(value);

export const dataUrlToFile = (dataUrl: string, filename: string): File | null => {
  const match = dataUrl.match(/^data:([^;]+);base64,(.+)$/);

  if (!match) {
    return null;
  }

  const mime = match[1];
  const b64 = match[2];

  if (!mime || !b64) {
    return null;
  }

  try {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);

    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }

    return new File([bytes], filename, { type: mime });
  } catch {
    return null;
  }
};

const IMPORTABLE_FIELDS = [
  'name',
  'description',
  'source_url',
  'source_urls',
  'default_settings',
  'trigger_phrases',
  'cpu_only',
] as const;

export const buildExportData = (model: ModelConfig): Record<string, unknown> => {
  const data: Record<string, unknown> = {};

  if (typeof model.name === 'string' && model.name.length > 0) {
    data.name = model.name;
  }

  if (typeof model.description === 'string' && model.description.length > 0) {
    data.description = model.description;
  }

  if (typeof model.source_url === 'string' && model.source_url.length > 0) {
    data.source_url = model.source_url;
  }

  if (model.source_urls?.length) {
    data.source_urls = model.source_urls;
  }

  if (model.default_settings !== undefined && model.default_settings !== null) {
    data.default_settings = model.default_settings;
  }

  if (model.trigger_phrases !== undefined && model.trigger_phrases !== null) {
    data.trigger_phrases = model.trigger_phrases;
  }

  if (model.cpu_only !== undefined && model.cpu_only !== null) {
    data.cpu_only = model.cpu_only;
  }

  return data;
};

export const validateImportData = (data: unknown): data is Record<string, unknown> => {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) {
    return false;
  }

  const obj = data as Record<string, unknown>;

  if (obj.name !== undefined && obj.name !== null && typeof obj.name !== 'string') {
    return false;
  }

  if (obj.description !== undefined && obj.description !== null && typeof obj.description !== 'string') {
    return false;
  }

  if (obj.source_url !== undefined && obj.source_url !== null) {
    if (typeof obj.source_url !== 'string') {
      return false;
    }

    if (obj.source_url.length > 0 && !isSafeUrl(obj.source_url)) {
      return false;
    }
  }

  if (obj.source_urls !== undefined && obj.source_urls !== null) {
    if (
      !Array.isArray(obj.source_urls) ||
      !obj.source_urls.every((url) => typeof url === 'string' && SOURCE_LINK_PATTERN.test(url))
    ) {
      return false;
    }
  }

  if (obj.cover_image !== undefined && obj.cover_image !== null) {
    if (typeof obj.cover_image !== 'string' || !isImageDataUrl(obj.cover_image)) {
      return false;
    }
  }

  if (obj.trigger_phrases !== undefined) {
    if (!Array.isArray(obj.trigger_phrases) || !obj.trigger_phrases.every((phrase) => typeof phrase === 'string')) {
      return false;
    }
  }

  if (obj.default_settings !== undefined) {
    if (
      typeof obj.default_settings !== 'object' ||
      obj.default_settings === null ||
      Array.isArray(obj.default_settings)
    ) {
      return false;
    }
  }

  if (obj.cpu_only !== undefined && typeof obj.cpu_only !== 'boolean') {
    return false;
  }

  return true;
};

/** PATCH only supported config fields and report incompatible ones; upload cover images separately. */
export const partitionImportableFields = (
  data: Record<string, unknown>,
  model: ModelConfig,
  fp8StorageSupported = false
): { body: Record<string, unknown>; skipped: string[] } => {
  const body: Record<string, unknown> = {};
  const skipped: string[] = [];

  for (const field of IMPORTABLE_FIELDS) {
    if (data[field] === undefined || data[field] === null) {
      continue;
    }

    if (!(field in model)) {
      skipped.push(field);
    } else if (field === 'default_settings') {
      const settings = data.default_settings as Record<string, unknown>;
      const storageOptions = model.weight_storage_options ?? [];
      const imported: Record<string, unknown> = { ...settings };
      const hasStorageSelector = settings.weight_storage !== undefined && settings.weight_storage !== null;
      const storageSelector = settings.weight_storage === 'fp8_scaled' ? 'fp8_invokeai' : settings.weight_storage;
      const selectorAvailable =
        typeof storageSelector === 'string' && storageOptions.some((option) => option === storageSelector);
      const hasFp8Shadow = Object.hasOwn(settings, 'fp8_storage') && settings.fp8_storage !== undefined;
      const hasFp8Setting = hasFp8Shadow && settings.fp8_storage !== null;
      const hasLegacySelectorPair = settings.weight_storage === null && hasFp8Shadow;
      const conflictsWithSavedSelector =
        !hasStorageSelector &&
        settings.fp8_storage === true &&
        model.default_settings?.weight_storage === 'fp8_invokeai';

      // Record exports include a null FP8 shadow. Sending it as a patch can clear the target's FP8 choice.
      if (hasFp8Shadow && !hasFp8Setting) {
        delete imported.fp8_storage;
      }

      if (hasStorageSelector && !selectorAvailable) {
        delete imported.weight_storage;
        skipped.push('default_settings.weight_storage');
        if (hasFp8Setting) {
          delete imported.fp8_storage;
          skipped.push('default_settings.fp8_storage');
        }
      } else {
        if (conflictsWithSavedSelector) {
          delete imported.fp8_storage;
          delete imported.weight_storage;
          skipped.push('default_settings.fp8_storage');
          if (settings.weight_storage === null) {
            skipped.push('default_settings.weight_storage');
          }
        } else {
          if (hasLegacySelectorPair) {
            delete imported.weight_storage;
            if (hasFp8Setting && !fp8StorageSupported) {
              skipped.push('default_settings.weight_storage');
            }
          }
          if (hasFp8Setting && !fp8StorageSupported) {
            delete imported.fp8_storage;
            skipped.push('default_settings.fp8_storage');
          }
        }
        if (settings.weight_storage === 'fp8_scaled' && selectorAvailable) {
          imported.weight_storage = storageSelector;
        }
      }

      if (Object.keys(imported).length > 0) {
        body.default_settings = imported;
      }
    } else {
      body[field] = data[field];
    }
  }

  return { body, skipped };
};
