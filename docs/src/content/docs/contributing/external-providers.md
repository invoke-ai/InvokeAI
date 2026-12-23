---
title: External Provider Integration
---

This guide covers:

1. Adding a new **external model** (most common; existing provider).
2. Adding a brand-new **external provider** (catalog file, config, invocation node and UI wiring).

## How external models are defined

External generation splits into two parts:

- **Protocols** (code) speak one wire format each: `invokeai/app/services/external_generation/protocols/`
  (`openai_images`, `gemini_generate_content`, `atlas_predictions`, `dashscope`, `seedream`, `minimax_images`).
  A protocol builds the request, polls, downloads and maps errors. It declares a `Profile`, the per-model settings
  it understands.
- **Catalog files** (data) describe provider instances and their models, one file per provider:
  `invokeai/app/services/external_generation/catalog/<provider_id>.json`. They ship in the wheel and are read once at
  startup.

A model for an existing provider needs a catalog entry, as long as the provider's protocol already speaks the model's
wire format.

## 1) Add a New External Model (Existing Provider)

Add an entry to the `models` list of the provider's catalog file. The order of the list is the order the install
dialog shows.

```json
{
  "provider_model_id": "my-model-id",
  "name": "Provider Model Name",
  "description": "Provider model (external API). Requires a configured OpenAI API key and may incur provider usage costs.",
  "capabilities": {
    "modes": ["txt2img", "img2img", "inpaint"],
    "supports_negative_prompt": false,
    "supports_reference_images": true,
    "max_images_per_request": 4
  },
  "default_settings": { "width": 1024, "height": 1024, "num_images": 1 },
  "panel_schema": { "prompts": [{ "name": "reference_images" }], "image": [{ "name": "dimensions" }] },
  "protocol_profile": { "api_family": "gpt_image" }
}
```

`protocol_profile` holds what differs between the models of one protocol. The fields belong to the protocol's
`Profile` class, which rejects unknown fields. A model without a profile gets the protocol's defaults:

| Protocol | Profile fields | Without a profile |
| --- | --- | --- |
| `openai_images` | `api_family` (`gpt_image` or `dall_e`), `timeout_seconds` | DALL-E request format, 120 s timeout |
| `atlas_predictions` | `size_style`, `size_presets`, `num_images_field`, `supports_seed`, `resolution_field` | the explicit-size schema |
| `dashscope` | `endpoint` (`sync` or `async`) | the request is refused: the model needs a catalog entry with an `endpoint` |
| `seedream` | `batch` | batch follows the model-ID prefix rule in `protocols/seedream.py` |
| `gemini_generate_content` | none | none |
| `minimax_images` | none | none |

Two models also need an entry in the web UI, which does not read the catalog: an OpenAI `gpt_image` model must be listed
in `OPENAI_GPT_IMAGE_MODEL_IDS` and a Seedream `batch` model must match `SEEDREAM_BATCH_MODEL_PREFIXES`, both in
`invokeai/frontend/webv2/src/features/generation/core/externalProvider.ts`.

### File format

Every catalog file is `{"schema_version": 1, "provider": {...}, "models": [...]}`:

- `provider`: `id`, `name`, `protocol`, `base_url` and an optional `min_invoke_version`. A base URL set in the app
  config (`external_<provider_id>_base_url`) overrides `base_url`.
- `models[]`: `provider_model_id`, `name`, `description`, `capabilities`, and optionally `default_settings`,
  `panel_schema`, `protocol_profile` and `min_invoke_version`.
- A `min_invoke_version` makes the provider or model usable only on that Invoke release or newer. A model that needs a newer Invoke is not
  installed, and generating with it fails with the version it needs. Locked models are written to the log, not
  listed in the UI. Only the major.minor.patch of the running version counts, so pre-release, dev and post builds count
  as their release (`7.2.0rc1` and `7.2.0.post1` are `7.2.0`).
- A file with a `schema_version` newer than this Invoke reads is skipped as a whole.

Loading never stops startup. A file, provider or model that does not validate is skipped and logged with the file name
and the JSON location, and the other models stay usable. A duplicate provider `id` or `provider_model_id` is such an
error, and so are an unknown `protocol` and a provider `id` without the config fields `external_<id>_api_key` and
`external_<id>_base_url`.

### Required description text

Catalog model descriptions must clearly state:

- an API key is required
- usage may incur provider-side costs

### Capabilities must be accurate

These flags directly control UI visibility and request payload fields:

- `supports_negative_prompt`
- `supports_seed`
- `supports_guidance`
- `supports_steps`
- `supports_reference_images`

`supports_steps` is especially important: if `False`, steps are hidden for that model and `steps` is sent as `null`.

### Source string stability

An installed model is tied to the catalog in two ways. Keep both stable:

- The capabilities, default settings and panel schema overlay is matched by the record's `source`, parsed as
  `external://<provider_id>/<provider_model_id>` (derived from the IDs when the source is empty). A record whose source
  names no catalog model keeps its own data.
- The protocol profile is matched by the record's `provider_id` and `provider_model_id`, whatever its source says.

Starter-model installation detection and the model manager's External Provider section use the source as well: a
record whose `source` matches a catalog model is catalog-managed there and shows its routing, capabilities and
defaults read-only, because a changed route would keep the matched entry's capabilities.

The catalog loader rejects a duplicate `provider_model_id` within a provider.

### Install behavior notes

- Catalog models are listed as starter models and managed in **External Providers** setup (not the regular Starter Models tab).
- Canvas compiles `txt2img` and `img2img` for external models; `inpaint` is refused on Canvas because its keep-mask does not match any provider's edit-mask contract (the workflow editor nodes still accept `mask_image`). For a model with `resolution_presets`, `aspect_ratio_sizes` or `allowed_aspect_ratios`, the Canvas requests one of the model's own sizes (the closest aspect ratio, then the smallest size covering the bounding box). `_bucket_request` passes a fixed size or an exact multiple of an allowed ratio through unchanged; a resolution preset whose rounded size is off its exact ratio may be nudged by a pixel, which is harmless because the provider sizes its output from the ratio and the preset's name. A `txt2img` result is scaled to cover the bounding box and center-cropped; an `img2img` init image is resized to the request size and the result resized back. Keep these capabilities accurate: the crop is planned from them.
- Catalog models auto-install when a provider is configured.
- Removing a provider API key removes installed external models for that provider.

## 2) Credentials and Config

External provider API keys are stored separately from `invokeai.yaml`:

- default file: `~/invokeai/api_keys.yaml`
- resolved path: `<INVOKEAI_ROOT>/api_keys.yaml`

Non-secret provider settings (for example base URL overrides) stay in `invokeai.yaml`.

Environment variables are still supported, e.g.:

- `INVOKEAI_EXTERNAL_GEMINI_API_KEY`
- `INVOKEAI_EXTERNAL_OPENAI_API_KEY`

## 3) Add a New Provider (Only If Needed)

A provider needs all of the following, even when an existing protocol speaks its wire format:

1. Config fields in `invokeai/app/services/config/config_default.py`: `external_<provider>_api_key` and
   `external_<provider>_base_url` (the loader skips a provider without them).
2. The provider's entry in `EXTERNAL_PROVIDER_FIELDS` in `invokeai/app/api/routers/app_info.py`.
3. A catalog file `invokeai/app/services/external_generation/catalog/<provider>.json` with the `provider` block (its
   `protocol` and default `base_url`) and the models. Providers appear in the install dialog in file-name order.
4. A protocol, only if no existing one speaks the wire format: subclass `ExternalProtocol` in
   `invokeai/app/services/external_generation/protocols/`, set `protocol_id`, a `Profile` for the per-model settings
   and `generate()`, and register it in `PROTOCOLS` (`protocols/__init__.py`).
5. An invocation node for the provider in `invokeai/app/invocations/external_image_generation.py`.
6. The web UI: the provider's node type in the map in
   `invokeai/frontend/webv2/src/features/generation/core/baseGenerationPolicies.ts`, and its key card in
   `invokeai/frontend/webv2/src/features/models/ui/credentials/ExternalProviderKeyCards.tsx`.
7. Regenerated API types, since the provider list and invocation schema are part of the generated API contract
   (see `invokeai/frontend/api/AGENTS.md`).

## 4) Optional Manual Installation

You can also install external models directly via:

`POST /api/v2/models/install?source=external://<provider_id>/<provider_model_id>`

If omitted, `path`, `source`, and `hash` are auto-populated for external model configs.
Set capabilities conservatively; the external generation service enforces capability checks at runtime.
