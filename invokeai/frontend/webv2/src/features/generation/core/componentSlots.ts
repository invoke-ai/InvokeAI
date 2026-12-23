interface ComponentSlotFields {
  setting: string;
  /** English name, as `widgets.generate.switchSubjects` words it, for the issue text the locale nests it into. */
  label: string;
  holds: 'component' | 'main' | 'vae';
  /** The slot only exists beside a pick of this slot; one without goes too. */
  dependsOn?: string;
}

/** Recall reads only slots with a `persistenceKey`, so `recallKeys` requires one. */
interface PersistedSlotFields {
  /**
   * The slot's name in `default_settings.components` and in the generation record; `^[a-z0-9_]+$`, as the backend
   * requires. A slot without one has no stored default and no generic recall reader.
   */
  persistenceKey: string;
  /** Record keys recall reads instead of `persistenceKey`; the first one recorded wins. */
  recallKeys?: readonly string[];
}

interface UnpersistedSlotFields {
  persistenceKey?: never;
  recallKeys?: never;
}

type ComponentSlotRow = ComponentSlotFields & (PersistedSlotFields | UnpersistedSlotFields);

/**
 * One row per component slot of `GenerateSettings`. Order is observable: issues and model-switch changes list slots in
 * it, and recall applies recorded components in it, judging each beside those before it. So a slot follows the slots
 * it is judged beside: a dependent after its parent, the component source after every encoder.
 */
const COMPONENT_SLOT_ROWS = [
  { holds: 'component', label: 'CLIP Embed', persistenceKey: 'clip_embed_model', setting: 'clipEmbedModel' },
  { holds: 'component', label: 'CLIP G', persistenceKey: 'clip_g_model', setting: 'clipGEmbedModel' },
  { holds: 'component', label: 'CLIP L', persistenceKey: 'clip_l_model', setting: 'clipLEmbedModel' },
  { holds: 'component', label: 'Mistral encoder', persistenceKey: 'mistral_encoder', setting: 'mistralEncoderModel' },
  { holds: 'component', label: 'Qwen3 encoder', persistenceKey: 'qwen3_encoder', setting: 'qwen3EncoderModel' },
  // Qwen2.5-VL, unlike `qwen3VLEncoderModel`.
  {
    holds: 'component',
    label: 'Qwen VL encoder',
    persistenceKey: 'qwen_image_qwen_vl_encoder',
    setting: 'qwenVLEncoderModel',
  },
  { holds: 'component', label: 'Qwen3-VL encoder', persistenceKey: 'qwen3_vl_encoder', setting: 'qwen3VLEncoderModel' },
  // The mmproj file a GGUF Qwen3-VL encoder needs to read reference images.
  {
    dependsOn: 'qwen3VLEncoderModel',
    holds: 'component',
    label: 'Qwen3-VL vision tower',
    persistenceKey: 'qwen3_vl_vision_tower',
    setting: 'qwen3VLVisionTowerModel',
  },
  { holds: 'component', label: 'Qwen3.5 encoder', persistenceKey: 'qwen3_5_encoder', setting: 'qwen35EncoderModel' },
  // A standalone MOSS-TARD table; empty uses the table embedded in the main model, where it has one.
  {
    holds: 'component',
    label: 'Artist engrams',
    persistenceKey: 'moss_image_engram_model',
    setting: 'mossImageEngramModel',
  },
  // Only Canvas inpaint and outpaint read it.
  {
    holds: 'component',
    label: 'Inpaint adapter',
    persistenceKey: 'anima_inpaint_adapter',
    setting: 'animaInpaintAdapterModel',
  },
  {
    holds: 'component',
    label: 'Prompt upsampler',
    persistenceKey: 'flux3_prompt_upsampler',
    setting: 'flux3PromptUpsamplerModel',
  },
  { holds: 'component', label: 'Wan T5 encoder', persistenceKey: 'wan_t5_encoder_model', setting: 'wanT5EncoderModel' },
  {
    holds: 'main',
    label: 'Low-noise expert',
    persistenceKey: 'wan_transformer_low_noise',
    setting: 'wanLowNoiseModel',
  },
  // Required with a single-file conditional-branch main; a Diffusers pipeline brings its own.
  {
    holds: 'main',
    label: 'Unconditional transformer',
    persistenceKey: 'ideogram4_unconditional_model',
    setting: 'ideogram4UnconditionalModel',
  },
  { holds: 'component', label: 'T5 encoder', persistenceKey: 't5_encoder', setting: 't5EncoderModel' },
  // Trained per backbone, so it must match the main model's base.
  { holds: 'component', label: 'PiD decoder', persistenceKey: 'pid_decoder', setting: 'pidDecoderModel' },
  { holds: 'component', label: 'Gemma-2 encoder', persistenceKey: 'gemma2_encoder', setting: 'gemma2EncoderModel' },
  // Null uses the main model's bundled VAE. Its default is `default_settings.vae`; recall has dedicated readers.
  { holds: 'vae', label: 'VAE', setting: 'vae' },
  // Last: a FLUX.2 source stays only beside the encoder it leaves to a standalone pick. Stored defaults name it
  // `component_source`; each family's record names it its own way.
  {
    holds: 'main',
    label: 'Component source',
    persistenceKey: 'component_source',
    recallKeys: [
      'mistral_source',
      'minimax_h3_image_component_source',
      'qwen3_source',
      'qwen_image_component_source',
      'wan_component_source',
    ],
    setting: 'componentSourceModel',
  },
] as const satisfies readonly ComponentSlotRow[];

export type ComponentSlotDefinition = (typeof COMPONENT_SLOT_ROWS)[number];

export type GenerateComponentValueKey = ComponentSlotDefinition['setting'];

type DefaultComponentSlotDefinition = Extract<ComponentSlotDefinition, { persistenceKey: string }>;

interface ComponentSlotKeys extends ComponentSlotFields {
  setting: GenerateComponentValueKey;
  dependsOn?: DefaultComponentSlotDefinition['setting'];
}

export type ComponentSlot = ComponentSlotKeys & (PersistedSlotFields | UnpersistedSlotFields);

/** A slot a main model can store a default model for. */
export interface DefaultComponentSlot extends ComponentSlotKeys, PersistedSlotFields {
  setting: DefaultComponentSlotDefinition['setting'];
  holds: DefaultComponentSlotDefinition['holds'];
}

export const COMPONENT_SLOTS: readonly ComponentSlot[] = COMPONENT_SLOT_ROWS;

export const GENERATE_COMPONENT_VALUE_KEYS: readonly GenerateComponentValueKey[] = COMPONENT_SLOTS.map(
  (slot) => slot.setting
);

export const DEFAULT_COMPONENT_SLOTS: readonly DefaultComponentSlot[] = COMPONENT_SLOTS.filter(
  (slot): slot is DefaultComponentSlot => slot.persistenceKey !== undefined
);

export const getComponentSlot = (setting: GenerateComponentValueKey): ComponentSlot =>
  COMPONENT_SLOTS.find((slot) => slot.setting === setting)!;

export const getDefaultComponentSlot = (persistenceKey: string): DefaultComponentSlot | undefined =>
  DEFAULT_COMPONENT_SLOTS.find((slot) => slot.persistenceKey === persistenceKey);
