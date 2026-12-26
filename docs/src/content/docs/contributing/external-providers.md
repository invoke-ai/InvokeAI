---
title: External Provider Integration
---

This guide covers:

1. Adding a new **external model** (most common; existing provider).
2. Adding a brand-new **external provider** (a provider file, and a protocol only if none speaks its wire format).

## How external models are defined

External generation splits into two parts:

- **Protocols** (code) speak one wire format each: `invokeai/app/services/external_generation/protocols/`
  (`openai_images`, `gemini_generate_content`, `atlas_predictions`, `dashscope`, `seedream`,
  `minimax_images`). A protocol builds the request, polls, downloads and maps errors. It declares a `Profile`, the
  per-model settings it understands.
- **Catalog files** (data) describe provider instances and their models, one file per provider. The official files
  live in `invokeai/app/services/external_generation/catalog/<provider_id>.json` and ship in the wheel. At startup
  Invoke copies them into `<INVOKEAI_ROOT>/external_models/` (see "The external models folder" below) and reads the
  catalog from that folder, which can hold the admin's own files too.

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
| `atlas_predictions` | `size_style`, `size_presets`, `num_images_field`, `supports_seed`, `resolution_field`, `image_field`, `image_field_style`, `image_transport` | the explicit-size schema, no image inputs |
| `dashscope` | `endpoint` (`sync` or `async`), `enable_interleave` | the request is refused: the model needs a catalog entry with an `endpoint` |
| `seedream` | `batch`, `sequential` | batch follows the model-ID prefix rule in `protocols/seedream.py`; sequential generation on |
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
shows every option of the selected model and does not use `step`. There each option is an input of the generic node that takes a value directly or a connection from another node: a Float or Integer for a number option, a String, an Iterate item or an enum output for an enum option (an enum output connects only when every one of its choices is one of the option's; a String or Iterate item cannot be checked in the editor, so the server checks the value against the choices and fails the run with an error naming the option otherwise). The server converts a Float or Integer given for a string option, connected or set directly, to text. A batch node cannot drive an option: batches substitute a node's own fields, which options are not. A connected value replaces a direct one, passes the same server checks, and is recorded with the other options. Changing the model drops the connections to options the new model does not declare or whose source type no longer fits, and connecting the model input removes all option connections. The options of a model whose definition is missing or needs a newer Invoke are unknown. If the selected model's definition goes missing (a broken or missing catalog file), the node keeps its option inputs, values and connections. Choosing such a model instead of another one removes the previous model's option inputs and their connections; the model itself cannot generate (see [source string stability](#source-string-stability)). Choosing a catalog model again brings its inputs back with their defaults. `step` is a suggestion everywhere, never a validity rule: the server accepts any value inside `min` and `max`. A parent workflow cannot override the model of a called child's `external_image_generation` node, since the child's options depend on it. It also offers none of the node's option inputs: the child runs with the values saved in it.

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

Every catalog file is `{"schema_version": 2, "revision": 1, "provider": {...}, "models": [...]}`:

- `revision`: an integer of at least 1, raised by one with every change to the file. Official files (the ones in
  `catalog/` and in the online catalog) must carry it; an admin's own files may omit it. It decides whether a file is
  newer: see "The online catalog" below. A `revision` that is not a positive integer is an error of the file.
- `$schema` (optional) names the JSON Schema of the file for editors; the loader ignores it.
- `provider`: `id`, `name`, `protocol`, `base_url`, and optionally `description`, `auth`, `extra_headers`,
  `extra_query`, `path_prefix`, `option_sets` and `min_invoke_version`. A base URL the admin configured overrides
  `base_url`. Omit `base_url` for a provider that has no shared endpoint (one URL per customer, such as
  `https://<resource>.services.ai.azure.com`): the admin must then set the base URL on the provider's key card, and
  the provider counts as not configured until they do. Such a file needs `schema_version` 2; in a version 1 file the
  missing `base_url` is an error of the file, so an Invoke that reads only version 1 refuses it. See "Authentication
  and base URLs" below.
- A file with no `provider` block carries only `models`, for a provider that another file defines. It names the
  provider once in a file-level `provider_id`, or in a `provider_id` on each model. A model of a file that has a
  `provider` block belongs to that provider.
- `models[]`: `provider_model_id`, `name`, `description`, `capabilities`, and optionally `default_settings`,
  `panel_schema`, `options`, `protocol_profile` and `min_invoke_version`.
- A `min_invoke_version` makes the provider or model usable only on that Invoke release or newer. A model that needs a newer Invoke is not
  installed, and generating with it fails with the version it needs. Locked models are written to the log, not
  listed in the UI. Only the major.minor.patch of the running version counts, so pre-release, dev and post builds count
  as their release (`7.2.0rc1` and `7.2.0.post1` are `7.2.0`).
- A file with a `schema_version` newer than this Invoke reads is skipped as a whole. Version 2 is the first with the sampling fields (`supports_strength`, `min_input_images`, `steps` / `guidance` / `strength` controls and defaults) and the image-input profile fields; this Invoke reads versions 1 and 2, and the bundled files are version 2, so an Invoke that only reads version 1 keeps its own copy.

Loading never stops startup. A file, provider or model that does not validate is skipped and logged with the file name
and the JSON location, and the other models stay usable. The admin sees the same errors in the Model Manager. A provider
`id` is lower case letters and digits, separated by single `-` or `_`, so it can be part of an environment variable name.
An unknown `protocol` is an error, too.

### The external models folder

The catalog is read from `<INVOKEAI_ROOT>/external_models/`, never from the wheel directly. At startup Invoke syncs the
official files into it. `.invoke-manifest.json` records the SHA-256 of each official file as Invoke last wrote it, and
that tells an untouched file from one the admin edited or deleted: untouched files follow the shipped version, edited
files stay and report an available update, deleted files stay deleted until the admin restores them, and files Invoke no
longer ships are removed when untouched and kept as the admin's own when edited. The admin restores or overwrites an
official file through `POST /api/v1/app/external_models/catalog/files/{name}/restore`; the catalog and its providers
reload in place at once. Restore never installs a lower revision than the one recorded unless the request passes
`allow_older=true` (see "The online catalog"). `GET /api/v1/app/external_models/catalog` lists every file with its kind, whether an update is
available and its load errors, and every model with the file that defines it (`overridden_by` on a replaced official
definition, `required_version` on a model that needs a newer Invoke). `folder_error` is set when the folder cannot be
used; the shipped catalog is then loaded read-only. Hand edits in the folder take effect at the next start; restore and
overwrite reload at once. A file that cannot be read is a load error of that file, never an exception, and a file whose
bytes equal the shipped one is the official, unchanged file whatever the manifest says (this heals an interrupted sync).
A lost manifest brings back official files the admin had deleted.

Rules for the files in the folder:

- Official files, edited or not, load first. Every other file is the admin's own, loaded after them; that includes an
  edited file a newer Invoke no longer ships. Dotfiles are ignored.
- A model of an admin file with the same `(provider_id, provider_model_id)` as an official model replaces it; the model
  shows as overridden by that file. Two admin files defining the same model make it an error for both, and the
  official definition stays (nothing is overridden). Two files defining the same provider: the first loaded keeps it
  (official files, then by file name), and the other fails with an error naming both files. Provider IDs are compared
  the way credentials are, case-folded with `-` and `_` alike, because one key serves them: `my-llm` and `my_llm` are
  one provider.
- The IDs of the providers Invoke ships are reserved for the official files, whatever state those files are in
  (deleted, broken or edited). A file of the admin's that defines one fails with an error. Otherwise a key stored for
  the shipped provider would be sent to whatever base URL such a file names.
- A model for a provider no file defines fails; the rest of its file loads.

A package change to a shipped file therefore reaches users who never edited it, and only them, and only when it raises
the file's `revision`: the manifest stores the revision of the official file Invoke last wrote, and the startup sync
replaces an untouched file only with a higher one. The same bytes at the same revision, or a lower bundled revision after
the file was updated online, change nothing (a bundled file that differs at the same revision is logged at debug). To see
what an admin changed, compare the folder file with the shipped one. **When you change a shipped file, raise its
`revision` by one**; without it, nobody receives the change.

### The online catalog

The repository `invoke-ai/external-models` publishes the provider files between releases. Its layout is
`providers/<name>.json` (the files, with `revision`), `index.json`, `schemas/<invoke-version>.json`, and the CI that
checks them. `index.json` lists every file:

```json
{
  "index_version": 1,
  "files": [
    {
      "name": "gemini.json",
      "revision": 3,
      "schema_version": 1,
      "sha256": "<SHA-256 of the file's bytes, lower case hex>",
      "min_invoke_version": "7.1.0"
    }
  ]
}
```

`name` is a plain file name (`^[a-z0-9][a-z0-9_-]*\.json$`, and not a Windows device name such as `nul`, `con` or
`com1`). `min_invoke_version` is optional; set it on any file that an Invoke older than that release cannot read, which
includes every file with a `schema_version` newer than the one the older release supports. Invoke ignores keys it does
not know and refuses an index with a newer `index_version`. One entry that is not valid (for example a
`min_invoke_version` that is not a version) does not spoil the others: that file shows as broken, with the reason.

An admin's check (`POST /api/v1/app/external_models/catalog/check`, or `external_models_check_on_startup`) fetches
`<external_models_catalog_url>index.json` (1 MiB at most, 256 files at most, 30 s at most, no credentials, no redirect to
another origin) and stores it in `.invoke-online-index.json` beside the manifest, with the catalog URL, the time of the
last success (`checked_at`) and of the last attempt (`attempted_at`), and the last error. A cache of another URL or of
an unknown format counts as no check. A check never fails the request and takes no lock while it fetches.
`GET /api/v1/app/external_models/catalog` then reports per file `status`, `update_source`, `local_revision`,
`online_revision` and `required_version`, and for the catalog `online_checked_at`, `online_attempted_at` and
`online_error`.

`POST /api/v1/app/external_models/catalog/update` with `{"files": [...] | null, "overwrite_modified": [...]}` takes
each requested file from the newest source: the file a newer Invoke ships when its revision is the higher or equal (no
check needed), else the online file from the stored index. An online file is downloaded from `<url>providers/<name>`,
verified against its `sha256`, checked against the index (`schema_version`, `revision`), loaded once on its own with
the folder's loader, and only then written atomically and recorded in the manifest. A file keeps the provider ID its
name had. A new file cannot take a reserved ID, an ID that any file of the folder states (even a broken one), an ID
another file of the same batch took, or an ID that has a stored key or base URL, because that key would go to the new
file's base URL. `files: null` applies the untouched official files with an update; adding a new file or restoring a
removed one needs its name. An edited file needs its name in `overwrite_modified`, and a name there is re-applied even
at the revision it already has (restore: the newest source, the shipped file when its revision is not lower than the
online one, else the online one). One failing file is reported in `results` and does not stop the rest. The catalog then reloads in place,
whatever happened, and the starter models of configured providers are queued, minus the dismissed ones. A file the
update wrote but could not record in the manifest is reported as updated, and the next sync records it when the stored
index lists its bytes. `POST .../catalog/files/{name}/remove` deletes a file the online catalog added and no longer lists
(an edited one stays as the admin's own file, and its provider ID is released). Restore, update and remove share one
lock (`CATALOG_OPERATION_LOCK`); a second request while one runs gets 409. The update holds the lock while it fetches,
which the 30 s limit per file bounds.

An official file added from the online catalog is recorded in the manifest with `online: true` and its provider ID, so
the startup sync does not delete it as a file Invoke no longer ships, and its provider ID is reserved like a shipped one.
A shipped file that a later Invoke stops shipping is kept the same way while the stored index still lists it. When the
configured catalog's index lists the exact bytes of a tracked file, the manifest records that catalog URL and the index's
revision even if the hash already matched (a mirror, a changed URL), so the file follows the shipped revisions as one of
that catalog; the sync does this before it compares shipped revisions. A URL whose index lists other bytes is never
recorded.

Within one catalog nothing installs a revision lower than the one the manifest records: not the startup sync, an
update, `files: null`, or a name in `overwrite_modified` (an overwrite re-applies a revision, it never lowers it). A
revision recorded from another catalog URL does not count: such a file is offered the newest source of the configured
catalog or the shipped file, whatever its revision. An online revision below the recorded one was withdrawn and is
never installed. Only the file this Invoke ships can be older than the recorded revision, and only through a restore
that names `allow_older=true`.

A restore takes the newest source this Invoke can use. When what it would write is the shipped file and that is below
the recorded revision (the online file needs a newer Invoke, the index no longer lists the installed revision, was
withdrawn, or the download or validation of a newer one failed), the route answers 409 with
`detail: {"code": "older_revision_only", "message", "installed_revision", "available_revision"}`; the message says why
the newer source was not used. The same request with `?allow_older=true` writes the shipped file, also over an edited
file, and the manifest records the revision written, so a later higher revision, shipped or online, is offered and
applied as usual. The restore route answers like the update route: `results` has the file's outcome and message, the
`revision` written and, only when it replaced a higher one, `replaced_revision`; `status` is the listing afterwards.
Each official file in the listing has `restore_revision`, the revision a restore would write, and `installed_revision`;
`restore_revision` is unset when no route can restore the file (no usable source, an older shipped file that needs the
online index when none is stored, or a file whose own bytes load and only its index entry is unreadable). If no usable
source exists, the restore fails.

Tooling for the repository and for releases:

- `uv run python scripts/export_external_catalog_schema.py --output <path>` writes the JSON Schema of a provider file,
  built from `CatalogFile` in `external_catalog_schema.py`. The repository keeps one per Invoke version in
  `schemas/<invoke-version>.json` and validates every provider file against each of them; a file that fails a schema must
  have a `min_invoke_version` above that Invoke version. Per-protocol `protocol_profile` stays an open object.
- `uv run python scripts/sync_external_catalog.py [--url URL] [--dry-run]` pulls the online catalog into
  `invokeai/app/services/external_generation/catalog/` (hash-verified and validated like an update). It refuses a file
  whose revision is not above the repository's, and prints what was added, updated, left
  unchanged or kept. **Run it before each Invoke release** (it is a step of General Prep in the release process),
  review `git diff`, and commit the result, so the release ships the catalog as it is then. It writes nothing if any
  file is refused, and skips (without failing) files whose `min_invoke_version` or `schema_version` is newer than this
  Invoke.

### Authentication and base URLs

How a provider's API key is sent is part of its file:

| `auth` | The key is sent as |
| --- | --- |
| `bearer` | `Authorization: Bearer <key>` |
| `header:<Name>` | the header `<Name>` |
| `query:<Name>` | the query parameter `<Name>` |
| `none` | not at all: the provider needs no key and counts as configured |

Without `auth`, the protocol's default applies (`ExternalProtocol.default_auth`: `bearer`, and
`header:x-goog-api-key` for `gemini_generate_content`). The official files state it explicitly anyway.
`extra_headers` and `extra_query` are fixed values sent with every request (never a secret), and `path_prefix` is joined
after the base URL before every endpoint (`/v1`, `/openai`).

**The key goes only to the base URL's origin.** `ExternalProtocol._auth_for(url)` is the one place that adds the key,
the fixed headers and the fixed query: only when the scheme, host and port of `url` equal those of the effective base
URL (the admin's override, or the file's `base_url`). Every protocol request goes through it, and so do polls and
downloads. A result or poll URL on another host, such as an absolute URL in a provider's response, is fetched without
the key (`_get` sends it through the guarded session that refuses private addresses). A new protocol must build every
request to the provider with `_auth_for`, `_post` or `_get`, never by hand with `Authorization`. A transport error can carry
the URL, and so the key of a `query:` provider: put exception text into a message through `_scrub`.

A `base_url` (the file's or the admin's) is an absolute `https://` URL without query, fragment or credentials. `http://`
is accepted for hosts on the machine or a private network, for local OpenAI-compatible servers: loopback
(`localhost`, `127.0.0.0/8`, `::1`), private ranges (`10/8`, `172.16/12`, `192.168/16`, `fc00::/7`), link-local
(`169.254/16`, `fe80::/10`), names without a dot, and names ending in `.lan`, `.local`, `.internal` or `.home.arpa`.
Public hosts need `https`. The admin's override is validated by the settings route and again when a request is built,
because it can also come from the environment or a file. A stored override that breaks the rule is logged at startup,
returned as `base_url_error` on `GET /external_providers/config` (the reason never repeats the URL), and refused in
generation.

A provider without a default `base_url` is not configured, whatever its `auth`, until the admin has set one:
`GET /external_providers/config` returns `default_base_url: null` and `requires_base_url: true` for it, its status
message says the base URL is not set, and a request without one fails with a message that points at the key card.

Error messages from a provider (response bodies included) are scrubbed of the key for you: `ExternalProtocol` wraps
every `generate()` of its subclasses. A key whose provider file is gone has no key card; it can only be cleared in
`api_keys.yaml`. Keys saved by this version are written in the new format only, so a downgrade to 7.0 needs them
entered again.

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

`supports_negative_prompt` is false unless the entry says otherwise. A request value for a field the model does not
support (`negative_prompt`, `steps`, `guidance`, `strength`, which also needs an init image, and `seed`) is dropped by the
service with a debug log. The range of `steps`, `guidance` and `strength` is the `number_input_min` / `number_input_max`
of the model's `steps`, `guidance` or `strength` control in `panel_schema.generation`; the service rejects a value
outside it, and the web UI shows the control with that range. Defaults go in `default_settings`.

A protocol sends only some mask formats and sampling fields, and the loader refuses a model that declares one of these
that its protocol would leave out:

| Protocol | `mask_format` | `supports_negative_prompt` | `supports_steps`, `supports_guidance`, `supports_strength` |
| --- | --- | --- | --- |
| `openai_images` | `alpha` | no | no |
| `gemini_generate_content` | `binary` | no | no |
| `dashscope` | none | yes | no |
| `atlas_predictions` | none | yes | yes |
| `seedream`, `minimax_images` | none | no | no |

A `dashscope` model with the `async` endpoint also takes no input images, so it has only `txt2img`.

`supports_seed` is not checked, so declare it only for a protocol that sends the seed. `gemini_generate_content`,
`openai_images` and `minimax_images` never send one, although the bundled Gemini models declare `supports_seed`.
`seedream` sends none for `batch` models, and `atlas_predictions` none for a profile with `supports_seed: false`.

Other capabilities that shape a request:

- `max_reference_images` bounds the init image and the reference images together; `min_input_images` is the fewest a
  request needs in every mode, for models that only edit (it also lets Generate run with reference images alone).
- `mask_format` says what a model takes as a mask: `alpha` (RGBA PNG, transparent where the model regenerates) or
  `binary` (white where it regenerates). Callers pass Invoke's convention, black = regenerate, white = keep; the
  service converts it once (`image_utils.mask_to_provider_format`) before the protocol sees it, at the size of the init
  image, thresholded at 128. A mask that regenerates nothing is a capability error, and a mask outside `inpaint` mode is
  dropped. A model with `inpaint` in `modes` must have a `mask_format` other than `none`.
- The Atlas Cloud profile names the payload fields of image inputs: `image_field` (init image first, then references),
  `image_field_style` (`single` takes one image, `list` takes all), `image_transport` (`data_uri`, or `upload` to post
  each image to `/api/v1/model/uploadMedia` first and send the returned `download_url`).
- Gemini tags the base image and the mask of a `binary` model with `imageMetadata.referenceType`
  (`BASE_IMAGE`, `MASK`); the spelling of those keys is one table in `gemini_generate_content.py`.
- The Seedream profile's `sequential: false` leaves out `sequential_image_generation` for models that make one image per
  request; give such a model `max_images_per_request: 1`.

### Source string stability

An installed model is matched to its catalog entry by the record's `provider_id` and `provider_model_id`, everywhere:
the capabilities, default settings, panel schema and options overlay, the protocol profile, generation, and the check
that a starter model is installed. The record's `source` (`external://<provider_id>/<provider_model_id>`) only marks how
it was installed; auto-install also skips a catalog model whose source or IDs an installed record has.

A record without an entry has no definition. The API returns it with `definition_missing: true` (and `definition_error`
when its entry failed to load), the web UI locks it and does not offer it in the model picker, and generation refuses it
before any provider call. Its stored capabilities are never a fallback. A record whose entry needs a newer Invoke carries
`locked_version` instead. A record whose definition comes from an admin file that replaced an official one carries
`overridden_by`. None of these four fields is stored.

The catalog loader rejects a duplicate `provider_model_id` within a provider.

### Install behavior notes

- Catalog models are listed as starter models and managed in **External Providers** setup (not the regular Starter Models tab).
- Canvas compiles `txt2img` and `img2img` for external models, and inpaint and outpaint for models whose `modes` include `inpaint` (it passes the Canvas mask, black = regenerate, to the node; the backend converts it per `mask_format`). A model without `inpaint` keeps the refusal. For a model with `resolution_presets`, `aspect_ratio_sizes` or `allowed_aspect_ratios`, the Canvas requests one of the model's own sizes (the closest aspect ratio, then the smallest size covering the bounding box). `_bucket_request` passes a fixed size or an exact multiple of an allowed ratio through unchanged; a resolution preset whose rounded size is off its exact ratio may be nudged by a pixel, which is harmless because the provider sizes its output from the ratio and the preset's name. A `txt2img` result is scaled to cover the bounding box and center-cropped; an `img2img` init image is resized to the request size and the result resized back. Keep these capabilities accurate: the crop is planned from them.
- Catalog models auto-install when a provider is configured (a provider with `auth: none` always is), except models the
  admin deleted: deleting an external model remembers its source (`external_models.dismissed` in the app settings)
  and auto-install skips it. Installing the model again through `POST /api/v2/models/install` takes it off that list.
- Removing a provider API key removes installed external models for that provider. This is not remembered as a
  deletion, so the models return when the key is set again.

## 2) Credentials and Config

External provider keys are stored separately from `invokeai.yaml`, in `<INVOKEAI_ROOT>/api_keys.yaml`:

```yaml
external_providers:
  gemini: { api_key: "...", base_url: null }
```

The earlier top-level fields `external_<id>_api_key` and `external_<id>_base_url` (of `api_keys.yaml` and of
`invokeai.yaml`) are still read, and environment variables work as `INVOKEAI_EXTERNAL_PROVIDERS__<ID>__API_KEY` and
`__BASE_URL` (the ID in any case; `-` and `_` count the same). Precedence, highest first: that environment pattern, the
earlier `INVOKEAI_EXTERNAL_<ID>_API_KEY`, `api_keys.yaml` new format, `api_keys.yaml` earlier fields, `invokeai.yaml`.
The first save from the app rewrites the whole file in the new format and moves the earlier fields into it.

`invokeai/app/services/external_generation/credentials.py` owns resolving (`get_credentials`) and writing
(`save_credentials`); protocols, routes and startup ask it by provider ID. The routes accept any provider ID of the
catalog and return 404 for others. A provider needs no config field and no list entry in code.

## 3) Add a New Provider (Only If Needed)

A new provider is a provider file in the external models folder; for an official provider, a catalog file in
`invokeai/app/services/external_generation/catalog/<provider>.json` with the `provider` block (`id`, `name`,
`description`, `protocol`, the default `base_url`, and `auth`) and the models. Providers appear in the install dialog and
as key cards: official files first, then the admin's own, each by file name.

A protocol is needed only if no existing one speaks the wire format: subclass `ExternalProtocol` in
`invokeai/app/services/external_generation/protocols/`, set `protocol_id` (and `default_auth` if it is not `bearer`), a
`Profile` for the per-model settings and `generate()`, and register it in `PROTOCOLS` (`protocols/__init__.py`). Build
every request with `_auth_for`, `_post` or `_get`, and check `_ensure_configured` first.

The web UI builds its key cards from the catalog; a provider ID with no icon of its own gets a generic one. No
invocation node is needed: every external model runs through `external_image_generation`.

## 4) Installing a Model

A model with a catalog entry needs no install call: Invoke installs it for every configured provider at startup and when a
key is saved, and the starter models dialog lists it. A model the admin deleted earlier is installed again from that
dialog, or with:

`POST /api/v2/models/install?source=external://<provider_id>/<provider_model_id>`

The call does not define a model. For an ID that no catalog file describes it still creates a record, but that record is
`definition_missing` and cannot generate. To use a model Invoke does not list, add an entry for it first (section 1, in
a file of your own in the external models folder) and restart. A `dashscope` model needs `protocol_profile.endpoint`.
