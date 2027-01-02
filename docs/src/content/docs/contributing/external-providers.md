---
title: External Provider Integration
---

This guide covers:

1. Adding a new **external model** (most common; existing provider).
2. Adding a brand-new **external provider** (catalog file, config and UI wiring).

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

The web UI reads everything else from the model's catalog data. It needs no entry for a new model.

### Model options

Settings that only some models have (image quality, a thinking level, a watermark) are declared per model in the
catalog, under `options`. The web UI renders them, the server validates them, and the protocol writes them into the
provider request. Nothing about an option is written in code, and every model runs through the one
`external_image_generation` node.

`options` is either an inline list or the name of a list in the provider block's `option_sets`, which models of one
provider share:

```json
"provider": {
  "id": "openai",
  "option_sets": {
    "gpt_image": [
      {
        "key": "quality",
        "type": "enum",
        "values": ["auto", "high", "medium", "low"],
        "default": "auto",
        "request_field": "quality",
        "omit_values": ["auto"],
        "label": "Quality",
        "description": "Higher quality costs more and takes longer.",
        "value_labels": { "auto": "Auto", "high": "High", "medium": "Medium", "low": "Low" }
      }
    ]
  }
},
"models": [{ "provider_model_id": "gpt-image-1", "options": "gpt_image" }]
```

Each option has:

| Field | Meaning |
| --- | --- |
| `key` | Identifier (`a-z`, digits, `_`; starts with a letter), unique within the model. It is the key in a request's `provider_options`. |
| `type` | `enum`, `boolean`, `integer`, `number` or `string`. |
| `values` | The allowed values of an `enum`; not allowed on other types. |
| `min`, `max`, `step` | Range and suggested step of an `integer` or `number`. |
| `default` | Used when a request has no value. Required unless the option is `nullable`. |
| `nullable` | A null value means the provider decides: nothing is sent. The default is then usually `null`. Only an `enum`, `integer` or `number` can be nullable. |
| `request_field` | Dotted path in the request body that receives the value, e.g. `generationConfig.temperature`. |
| `omit_values` | Values that are not sent, e.g. `["auto"]` or `[false]`. |
| `request_values` | For an `enum`, the value to send where it differs from the value itself, e.g. `{"high": "HIGH"}`. |
| `requires_image_inputs` | The option is only used when the request has an init or reference image. The server drops it from every request without one; the Generate panel also hides it until an image input exists. |
| `label`, `description`, `value_labels` | English texts for the UI. |
| `translations` | Optional `{"<language>": {"label", "description", "value_labels"}}`; the UI falls back to the English texts. |

A nullable number option is shown as a toggle; switching it on starts at the midpoint of `min` and `max`, snapped to
`step`. That toggle and the hiding of `requires_image_inputs` options are Generate-panel behavior; the workflow editor
shows every option of the selected model and does not use `step`. There each option is an input of the generic node that takes a value directly or a connection from another node: a Float or Integer for a number option, a String, an Iterate item or an enum output for an enum option (an enum output connects only when every one of its choices is one of the option's; a String or Iterate item cannot be checked in the editor, so the server checks the value against the choices and fails the run with an error naming the option otherwise). The server converts a Float or Integer given for a string option, connected or set directly, to text. A batch node cannot drive an option: batches substitute a node's own fields, which options are not. A connected value replaces a direct one, passes the same server checks, and is recorded with the other options. Changing the model drops the connections to options the new model does not declare or whose source type no longer fits, and connecting the model input removes all option connections. A model the catalog does not describe has only the options its provider's API accepts for any model (see [source string stability](#source-string-stability)); the node shows those as it does a catalog model's. Where no such options exist, the model's options are unknown. If the selected model's options become unknown (a broken or missing catalog file), the node keeps its option inputs, values and connections. Choosing a model with unknown options instead of another one removes the previous model's option inputs and their connections, so the node runs without options; choosing a catalog model again brings its inputs back with their defaults. `step` is a suggestion everywhere, never a validity rule: the server accepts any value inside `min` and `max`. A parent workflow cannot override the model of a called child's `external_image_generation` node, since the child's options depend on it. It also offers none of the node's option inputs: the child runs with the values saved in it.

The generic node runs an `init_image` as `img2img` when its `mode` is still `txt2img`, so a model without `img2img`
refuses the request instead of generating without the image.

A request's values are checked before the provider is called. An unknown key, a value of the wrong type, outside the
enum or the range (or a number that is not finite), or a null on a non-nullable option fails the request with an error naming the option and the model.
Missing options take their default. A model without declared options takes none.

JSON bodies get nested objects for a dotted `request_field`. The multipart form of OpenAI's edits endpoint is flat: the
path becomes the field name `a[b]`, and booleans are sent as `true` or `false`.

A protocol writes the options after its own fields, and an option never replaces a value the protocol set or passes
through one: such a request fails with an error naming the option and its field. Do not name a field the protocol
always sets (`prompt`, `size`, ...), and give no two options of a model the same `request_field`. A `number` option is
always sent as a float, an `integer` as an integer. `omit_values` compare numbers by value (`0` equals `0.0`); a boolean
only equals a boolean.

A load-time error in an option (a bad key, a duplicate key, a default outside the values or range, `min` above `max`,
`values` on a non-enum option, a nullable boolean or string, a non-finite number, translated value labels for a value
that does not exist, two options sharing a `request_field` or one inside the other (`a` and `a.b`), an unknown set name) skips only the models that use it.

### Image limits

A model's `capabilities` can declare limits on one request. All are optional; a model without one has no such limit.
The server refuses a request that breaks a limit before it calls the provider, and the UI checks the same values, so
neither names a provider.

| Field | Limit |
| --- | --- |
| `max_total_images` | The images of one request, counting the init image, the reference images and the requested outputs together. Seedream's batch models declare 15. |
| `max_input_images` | The input images of one request, counting the init image and the references. MiniMax declares 16. |
| `min_image_pixels` | The smallest output area, width times height. MiniMax declares 655360. |
| `max_aspect_ratio` | The largest output aspect ratio, long side over short side. MiniMax declares 3, which allows 3:1 and 1:3. |

`max_reference_images` caps the references alone. In an img2img request the Canvas composite is the init image, so
the UI allows one reference fewer where `max_input_images` is the tighter limit. The generic node checks
`max_input_images` before it loads any image. A protocol may still validate the wire format itself, because an
administrator can edit the catalog files.

Like `options`, these limits are read from the catalog at runtime and are never stored with an installed model. A
model record whose `source` names no catalog model therefore cannot carry them.

### File format

Every catalog file is `{"schema_version": 1, "provider": {...}, "models": [...]}`:

- `provider`: `id`, `name`, `protocol`, `base_url`, and optionally `option_sets` and `min_invoke_version`. A base URL set in the app
  config (`external_<provider_id>_base_url`) overrides `base_url`.
- `models[]`: `provider_model_id`, `name`, `description`, `capabilities`, and optionally `default_settings`,
  `panel_schema`, `options`, `protocol_profile` and `min_invoke_version`.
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
- The protocol profile and the options are matched by the record's `provider_id` and `provider_model_id`, whatever its
  source says. A model the catalog does not describe by those takes only the options the provider's API accepts for any
  model (the protocol's `uncatalogued_options`); the API serves them for it, so the editors show them.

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
5. The web UI: the provider's key card in
   `invokeai/frontend/web/src/features/models/ui/credentials/ExternalProviderKeyCards.tsx`.
6. Regenerated API types, since the provider list is part of the generated API contract
   (see `invokeai/frontend/api/AGENTS.md`).

No invocation node is needed: every external model runs through `external_image_generation`.

## 4) Optional Manual Installation

You can also install external models directly via:

`POST /api/v2/models/install?source=external://<provider_id>/<provider_model_id>`

If omitted, `path`, `source`, and `hash` are auto-populated for external model configs.
Set capabilities conservatively; the external generation service enforces capability checks at runtime.
