/** owner/repo with optional :variant[:path] qualifiers - the HF repo shape. */
const HF_REPO_PATTERN = /^[\w.-]+\/[\w.-]+(:[\w./-]*)*$/;
/**
 * Extensions that mark a path as a model file. Anything else is a folder or a repo id: both commonly end in dotted
 * names ("Illustrious v1.0", "stabilityai/stable-diffusion-2.1"). Mirrors the backend's SINGLE_FILE_MODEL_SUFFIXES
 * (backend/model_manager/configs/factory.py) plus pkl and sft, which the backend refuses with a clear message
 * instead of a generic scan failure.
 */
const MODEL_FILE_EXTENSION_PATTERN = /\.(safetensors|ckpt|pt|pth|bin|gguf|onnx|pkl|sft)$/i;
const RELATIVE_PATH_PATTERN = /^\.{1,2}[\\/]/;

/** isInstallable narrows to a source with a label key; searches never share installable source shapes. */
export type SourceKind =
  | {
      isInstallable: true;
      /** The text without surrounding quotes: the value to scan or install. */
      source: string;
      looksLocal: boolean;
      looksUrl: boolean;
      looksRepo: boolean;
      localKind: 'file' | 'folder' | null;
      /** i18n key for the detected source kind. */
      labelKey: string;
    }
  | {
      isInstallable: false;
      looksLocal: false;
      looksUrl: false;
      looksRepo: false;
      localKind: null;
      labelKey: null;
    };

const classifyLocalPath = (value: string): 'file' | 'folder' => {
  if (/[\\/]$/.test(value)) {
    return 'folder';
  }

  const lastSegment = value.split(/[\\/]/).at(-1) ?? '';

  return MODEL_FILE_EXTENSION_PATTERN.test(lastSegment) ? 'file' : 'folder';
};

/** Explorer's "Copy as path" wraps the path in double quotes. */
const stripMatchingQuotes = (value: string): string => {
  const first = value[0];

  return value.length >= 2 &&
    (first === '"' || first === "'") &&
    value.endsWith(first) &&
    !value.slice(1, -1).includes(first)
    ? value.slice(1, -1).trim()
    : value;
};

/** Classify the box's text: a search term, or an installable source to Pull. */
export const classifySource = (input: string): SourceKind => {
  const value = stripMatchingQuotes(input);
  // POSIX absolute, drive letter, or UNC (\\server\share).
  const looksLocal = value.startsWith('/') || /^[A-Za-z]:[\\/]/.test(value) || /^\\\\[^\\/]/.test(value);
  const looksUrl = /^https?:\/\//i.test(value);
  // Relative paths fall through to search even if repo-shaped; inspect extensions before colon qualifiers so valid repo
  // file selectors remain installable.
  const looksRelativePath =
    RELATIVE_PATH_PATTERN.test(value) || MODEL_FILE_EXTENSION_PATTERN.test(value.split(':', 1)[0] ?? '');
  const looksRepo = !looksLocal && !looksUrl && !looksRelativePath && HF_REPO_PATTERN.test(value);

  if (!looksLocal && !looksUrl && !looksRepo) {
    return {
      isInstallable: false,
      labelKey: null,
      localKind: null,
      looksLocal: false,
      looksRepo: false,
      looksUrl: false,
    };
  }

  const localKind = looksLocal ? classifyLocalPath(value) : null;

  return {
    isInstallable: true,
    labelKey: looksLocal
      ? localKind === 'file'
        ? 'models.sourceKind.filePath'
        : 'models.sourceKind.folderPath'
      : looksUrl
        ? 'models.sourceKind.url'
        : 'models.sourceKind.hfRepo',
    localKind,
    looksLocal,
    looksRepo,
    looksUrl,
    source: value,
  };
};
