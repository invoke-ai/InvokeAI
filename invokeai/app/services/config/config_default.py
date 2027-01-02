# TODO(psyche): pydantic-settings supports YAML settings sources. If we can figure out a way to integrate the YAML
# migration logic, we could use that for simpler config loading.

from __future__ import annotations

import copy
import filecmp
import locale
import logging
import os
import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

import invokeai.configs as model_configs
from invokeai.app.services.files.files_common import DEFAULT_FILE_LIBRARY_MAX_BYTES, DEFAULT_FILE_UPLOAD_MAX_BYTES
from invokeai.app.util.remote_worker_security import RemoteWorkerSecurityMode
from invokeai.backend.model_hash.model_hash import HASHING_ALGORITHMS
from invokeai.frontend.cli.arg_parser import InvokeAIArgs

INIT_FILE = Path("invokeai.yaml")
API_KEYS_FILE = Path("api_keys.yaml")
DB_FILE = Path("invokeai.db")
LEGACY_INIT_FILE = Path("invokeai.init")
PRECISION = Literal["auto", "float16", "bfloat16", "float32"]
ATTENTION_TYPE = Literal["auto", "normal", "xformers", "sliced", "torch-sdp"]
ATTENTION_BACKEND = Literal["auto", "sage", "cudnn", "flash", "efficient", "math"]
NOISE_DTYPE = Literal["float32", "float16"]
SD_VAE_HALF_PRECISION = Literal["float16", "bfloat16"]
ROCM_AOTRITON = Literal["auto", "on", "off"]
ATTENTION_SLICE_SIZE = Literal["auto", "balanced", "max", 1, 2, 3, 4, 5, 6, 7, 8]
LOG_FORMAT = Literal["plain", "color", "syslog", "legacy"]
LOG_LEVEL = Literal["debug", "info", "warning", "error", "critical"]
SESSION_QUEUE_MODE = Literal["FIFO", "round_robin"]
IMAGE_SUBFOLDER_STRATEGY = Literal["flat", "date", "type", "hash"]
DB_SYNCHRONOUS = Literal["full", "normal"]
CONFIG_SCHEMA_VERSION = "4.0.3"
# Path prefixes owned by real routes/mounts. A `base_url` starting with one of these would collide
# with routing and silently brick the server, so it is rejected during validation.
RESERVED_BASE_URL_PREFIXES = {"api", "ws", "static", "docs", "redoc", "openapi.json", "locales", "assets"}
EXTERNAL_PROVIDER_CONFIG_FIELDS = (
    "external_alibabacloud_api_key",
    "external_alibabacloud_base_url",
    "external_atlascloud_api_key",
    "external_atlascloud_base_url",
    "external_gemini_api_key",
    "external_gemini_base_url",
    "external_minimax_api_key",
    "external_minimax_base_url",
    "external_openai_api_key",
    "external_openai_base_url",
    "external_seedream_api_key",
    "external_seedream_base_url",
)

logger = logging.getLogger(__name__)


class URLRegexTokenPair(BaseModel):
    url_regex: str = Field(description="Regular expression to match against the URL")
    token: str = Field(description="Token to use when the URL matches the regex")

    @field_validator("url_regex")
    @classmethod
    def validate_url_regex(cls, v: str) -> str:
        """Validate that the value is a valid regex."""
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"Invalid regex: {e}")
        return v


class InvokeAIAppConfig(BaseSettings):
    """Invoke's global app configuration.

    Typically, you won't need to interact with this class directly. Instead, use the `get_config` function from `invokeai.app.services.config` to get a singleton config object.

    Attributes:
        remote_workers_enabled: Enable Remote Workers on this instance (disabled by default).
        remote_worker_auto_transfer_enabled: Permit automatic Remote Worker model transfers on this instance.
        remote_worker_security_mode: Administrator-selected Remote Worker destination policy, independent of authentication.
        remote_worker_allowed_transfer_hosts: Administrator-approved incoming model transfer source hosts.
        remote_worker_model_transfer_host: Administrator-controlled advertised model transfer host.
        remote_worker_allowed_urls: Exact administrator-approved Remote Worker base URLs.
        remote_worker_hostname_addresses: Explicit IP address pins for approved Remote Worker hostnames.
        remote_worker_max_concurrent_lanes: Maximum number of concurrent remote execution lanes on this primary server.
        host: IP address to bind to. Use `0.0.0.0` to serve to your local network.
        port: Port to bind to.
        allow_origins: Allowed CORS origins.
        allow_credentials: Allow CORS credentials.
        allow_methods: Methods allowed for CORS.
        allow_headers: Headers allowed for CORS.
        ssl_certfile: SSL certificate file for HTTPS. See https://www.uvicorn.dev/settings/#https.
        ssl_keyfile: SSL key file for HTTPS. See https://www.uvicorn.dev/settings/#https.
        show_donation_link: Show the Donate to InvokeAI link in the frontend menus.
        log_tokenization: Enable logging of parsed prompt tokens.
        patchmatch: Enable patchmatch inpaint code.
        models_dir: Path to the models directory.
        convert_cache_dir: Path to the converted models cache directory (DEPRECATED, but do not delete because it is needed for migration from previous versions).
        download_cache_dir: Path to the directory that contains dynamically downloaded models.
        legacy_conf_dir: Path to directory of legacy checkpoint config files.
        db_dir: Path to InvokeAI databases directory.
        db_url: URL of a MySQL 8.4+ or MariaDB 10.11+ database to use instead of the SQLite database in `db_dir`, e.g. `mariadb+pymysql://invokeai:password@db.example/invokeai`. Needs the `mysql` extra. One InvokeAI process uses a database at a time. Read at startup only.
        db_synchronous: SQLite durability setting. `full`, the default and what InvokeAI has always used, flushes every commit to disk. `normal` acknowledges commits without waiting for that flush - measured at roughly 12x shorter commits on an SSD - and cannot corrupt the database under WAL, which is why it is refused, with a warning, when WAL is unavailable for the database file. What `normal` gives up is the most recent transactions on a power loss or OS crash: a just-written image record or queue status, not the image file itself.<br>Valid values: `full`, `normal`
        outputs_dir: Path to directory for outputs.
        image_subfolder_strategy: Strategy for organizing images into subfolders. 'flat' stores all images in a single folder. 'date' organizes by YYYY/MM/DD. 'type' organizes by image category. 'hash' uses first 2 characters of UUID for filesystem performance.<br>Valid values: `flat`, `date`, `type`, `hash`
        custom_nodes_dir: Path to directory for custom nodes.
        style_presets_dir: Path to directory for style presets.
        prompt_files_dir: Path to the directory holding prompt list files readable by the Prompts from File node. The node cannot read outside this directory.
        workflow_thumbnails_dir: Path to directory for workflow thumbnails.
        log_handlers: Log handler. Valid options are "console", "file=<path>", "syslog=path|address:host:port", "http=<url>".
        log_format: Log format. Use "plain" for text-only, "color" for colorized output, "legacy" for 2.3-style logging and "syslog" for syslog-style.<br>Valid values: `plain`, `color`, `syslog`, `legacy`
        log_level: Emit logging messages at this level or higher.<br>Valid values: `debug`, `info`, `warning`, `error`, `critical`
        log_sql: Log SQL queries. `log_level` must be `debug` for this to do anything. Extremely verbose.
        log_level_network: Log level for network-related messages. 'info' and 'debug' are very verbose.<br>Valid values: `debug`, `info`, `warning`, `error`, `critical`
        use_memory_db: Use in-memory database. Useful for development.
        dev_reload: Automatically reload when Python sources are changed. Does not reload node definitions.
        profile_graphs: Enable graph profiling using `cProfile`.
        profile_prefix: An optional prefix for profile output files.
        profiles_dir: Path to profiles output directory.
        max_cache_ram_gb: For separate-memory systems, the maximum amount of CPU RAM to use for model caching in GB. On native integrated-CUDA platforms, this limits the shared host/CUDA memory pool used by the model cache. If unset, the limit will be configured automatically based on available memory. In most cases, it is recommended to leave this unset.
        max_cache_vram_gb: The amount of VRAM to use for model caching in GB. If unset, the limit will be configured based on the available VRAM and the device_working_mem_gb. In most cases, it is recommended to leave this unset.
        reserve_vram_gb: The amount of VRAM (in GB) to subtract from the model cache's available memory budget. Defaults to 0.
        log_memory_usage: If True, a memory snapshot will be captured before and after every model cache operation, and the result will be logged (at debug level). There is a time cost to capturing the memory snapshots, so it is recommended to only enable this feature if you are actively inspecting the model cache's behaviour.
        model_cache_keep_alive_min: How long to keep models in cache after last use, in minutes. A value of 0 (the default) means models are kept in cache indefinitely. If no model generations occur within the timeout period, the model cache is cleared using the same logic as the 'Clear Model Cache' button.
        device_working_mem_gb: The amount of working memory to keep available on the compute device (in GB). Has no effect if running on CPU. If you are experiencing OOM errors, try increasing this value.
        enable_partial_loading: Enable partial loading of models. This enables models to run with reduced VRAM requirements (at the cost of slower speed) by streaming the model from RAM to VRAM as its used. In some edge cases, partial loading can cause models to run more slowly if they were previously being fully loaded into VRAM.
        keep_ram_copy_of_weights: Whether to keep a full RAM copy of a model's weights when the model is loaded in VRAM. If unset, Invoke disables the duplicate copy on integrated CUDA and keeps it on other devices. Keeping a RAM copy increases average RAM usage, but speeds up model switching and LoRA patching.
        offload_on_architecture_switch: When a session uses main models of another architecture than the previous one on the same GPU, move every model it does not use from VRAM to RAM before it runs. Models both sessions use stay. Switching back reloads the moved models from RAM, which costs a few seconds per switch when both architectures would have fit in VRAM together; turn this off if you alternate between such models.
        clear_vram_after_session: After every queue item (each image of a batch), move models held in separate VRAM to RAM and return the freed memory to the GPU driver. Integrated CUDA can also unload the duplicate CUDA copy when keep_ram_copy_of_weights is enabled; the physical-memory effect is hardware-dependent and unverified. With no retained copy, or on CPU, MPS and integrated XPU, there is no separate device pool to free. The models stay cached in RAM; the next item reloads them from there, which costs a few seconds (more with keep_ram_copy_of_weights off). Turn this on if a generation that runs fine the first time runs out of memory, or slows down sharply because memory pressure rises when it is repeated.
        fp8_compute: Whether to request FP8 tensor-core matmuls for eligible published or scaled FP8 weights. Defaults to false. On loaders with the Weight Storage selector (Krea-2 and Z-Image single-file transformers, LTX-2 transformers), the storage choice decides what stays FP8 and this switch only selects how retained weights execute. On other FP8 loaders the switch also decides whether a published FP8 checkpoint stays packed: with it on and a device that passes the matmul check it does; with it off and legacy FP8 Storage off, the weights are folded to the compute dtype at load, which takes about twice the memory. Where the device or layer does not qualify, retained FP8 weights use the decoded path. The device matmul check runs once per device and can delay the first use. Native FP8 changes activation precision and can change images at a fixed seed. Partially resident FP8 weights can use different paths depending on residency, so repeatable results require full residency. Does not convert dense weights or select weight storage.
        fp8_compute_full_precision_hints: Whether to honor checkpoint `full_precision_matrix_mult` hints for FP8 compute. Defaults to true, leaving hinted layers on the decoded path. Set false to ignore those hints and request FP8 matmul for otherwise eligible layers, with possible quality impact. Applies only to FP8 and only when `fp8_compute` is enabled. INT8 and NVFP4 always keep a layer marked `full_precision_matrix_mult` on the decoded path, whatever this setting says.
        int8_compute: Whether to request INT8 tensor-core matmuls for eligible rotated ComfyUI `int8_tensorwise` layers (convrot, group size 256, not marked `full_precision_matrix_mult`), including rotated INT8 copies saved by Invoke. Defaults to false. Requires an NVIDIA GPU with compute capability 8.0 or newer, Triton and BF16 or FP16 activations. Other devices and ineligible layers use the decoded path. Activation quantization is per token and can change images at a fixed seed. First use tunes kernels by layer shape and token-count bucket, which can pause generation; results are cached on disk across restarts. Does not select weight storage or convert dense weights.
        nvfp4_compute: Whether to request native NVFP4 matmuls for eligible NVFP4 layers already installed by the loader. Defaults to false. Only BF16 inference on the default CUDA stream with one visible GPU qualifies on Blackwell SM 12.x (currently 12.0 and 12.1), with an OS, CPU architecture, PyTorch and CUDA build matching the NVFP4 Compute guide. InvokeAI checks for the platform-specific minimum driver at runtime. It uses decoded BF16/FP16 execution if the driver version is older, missing or malformed. Newer drivers have not all been tested directly. The setting also falls back automatically on other devices, for unsupported layers and for layers marked `full_precision_matrix_mult`. Quantized arithmetic can change images at a fixed seed. Activation scaling spans the logical batch. First use runs a device check and validates the first result for each new shape, and optional Triton compilation can add to that, which can pause generation. Does not select weight storage or convert dense weights.
        async_weight_streaming: When a model is only partially loaded into VRAM, copy the weights it streams from RAM to the GPU asynchronously from page-locked RAM on a separate stream, overlapping with the computation, instead of one blocking copy per layer. Speeds up partially loaded models; images stay identical. Requires an NVIDIA or AMD (ROCm) GPU and keep_ram_copy_of_weights; falls back to the blocking copy automatically otherwise (Apple and Intel GPUs, the CPU, and GGUF or other specially quantized weights, which gain nothing from it). Copies in flight take up to about 384MB of VRAM; the model cache keeps that much free for them, so slightly less of such a model stays in VRAM. The RAM copy of the streamed weights is page-locked and stays locked while the model is in the cache, so models taking turns in VRAM lock it once (not swappable; at most 40% of physical RAM, where the weights of models not running are unlocked first); weights loaded from a file mapping are read into RAM when they are first locked. Has no effect on models that fit fully in VRAM.
        ram: DEPRECATED: This setting is no longer used. It has been replaced by `max_cache_ram_gb`, but most users will not need to use this config since automatic cache size limits should work well in most cases. This config setting will be removed once the new model cache behavior is stable.
        vram: DEPRECATED: This setting is no longer used. It has been replaced by `max_cache_vram_gb`, but most users will not need to use this config since automatic cache size limits should work well in most cases. This config setting will be removed once the new model cache behavior is stable.
        lazy_offload: DEPRECATED: This setting is no longer used. Lazy-offloading is enabled by default. This config setting will be removed once the new model cache behavior is stable.
        pytorch_cuda_alloc_conf: Configure the Torch CUDA memory allocator. This will impact peak reserved VRAM usage and performance. Setting to "backend:cudaMallocAsync" works well on many systems. The optimal configuration is highly dependent on the system configuration (device type, VRAM, CUDA driver version, etc.), so must be tuned experimentally. Unset on a ROCm build of PyTorch on Windows, "expandable_segments:True" is used.
        device: Preferred execution device. `auto` will choose the device depending on the hardware platform and the installed torch capabilities.<br>Valid values: `auto`, `cpu`, `cuda`, `mps`, `xpu`, `cuda:N`, `xpu:N` (where N is a device number)
        precision: Floating point precision. `float16` will consume half the memory of `float32` but produce slightly lower-quality images. The `auto` setting will guess the proper precision based on your video card and operating system.<br>Valid values: `auto`, `float16`, `bfloat16`, `float32`
        rocm_aotriton_experimental: Use AOTriton's fused (flash and memory-efficient) attention kernels on AMD GPUs that PyTorch marks experimental for them, such as the RX 7600/7700/7800 series, Ryzen AI 300/Max and the RX 9060 series, by setting TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL. Without them, attention on those GPUs runs on the slower math kernel, which also needs far more memory. `auto` turns them on only with a ROCm 10 build of PyTorch, and only when every GPU used for generation is one they were measured correct on (so far gfx1200, the RX 9060 series); `on` and `off` decide for any build and GPU. A TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL value already set in the environment takes precedence. Has no effect on other GPUs.<br>Valid values: `auto`, `on`, `off`
        sequential_guidance: Whether to calculate guidance in serial instead of in parallel, lowering memory requirements.
        noise_dtype: The dtype seeded noise is drawn in for SD1.5/SDXL, SD3, FLUX.1, FLUX.2, CogView4 and the Z-Image seed variance enhancer. `float32` draws the same noise on every platform. `float16` is the half-precision draw of earlier versions: on macOS it keeps the images your seeds gave before this update; on Windows and Linux both values give (nearly) the same images, and images made before the update cannot be reproduced there.<br>Valid values: `float32`, `float16`
        wan_memory_optimization: Enable experimental Wan memory optimizations at the cost of slower generation.
        pid_memory_optimization: Enable experimental PiD decode memory optimizations. Roughly halves the peak activation memory of a PiD decode; in exchange the decoded image changes slightly, because neither the chunked pixel pathway nor the float32 sampler intermediates are bit-exact with the default path.
        tiny_autoencoder_previews: Render denoising previews with an installed Tiny AutoEncoder instead of the linear latent projection. Install the matching Tiny AutoEncoder starter model; families without one keep linear previews. A preview costs a few tens of ms and up to about 1.1 GB of transient VRAM on an RTX 4090 (image decoders 0.15-0.65 GB, Wan video windows up to 1.1 GB); a TAE that does not fit in VRAM next to the running model can instead run on the CPU (its `Decode previews on CPU` setting in the model manager): previews are capped at 512 px there and a frame takes about 0.3-0.4 s (TAESDXL, TAEF2), 0.8-1.1 s (TAEW2.1, one frame) or 1.0-1.9 s (Wan two-frame window) on a Ryzen 9 7900 with 8 threads in float32, so previews update less often.
        attention_type: Attention type.<br>Valid values: `auto`, `normal`, `xformers`, `sliced`, `torch-sdp`
        attention_slice_size: Slice size, valid when attention_type=="sliced".<br>Valid values: `auto`, `balanced`, `max`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`
        attention_backend: Attention kernel for the attention inside diffusion models. `auto` uses PyTorch's exact SDPA kernels ranked flash, cuDNN, memory-efficient, math, taking the first one the GPU and build support for each call; it never selects a quantized one. `sage` uses SageAttention 2 for the models listed in the SageAttention docs: faster, most at high resolutions and for video, but quantized, so images differ slightly from `auto` at the same seed. SageAttention is installed separately and needs an NVIDIA GPU with compute capability 8.0 or newer; masked attention, text encoders and VAEs keep PyTorch SDPA. `cudnn`, `flash`, `efficient` and `math` rank that PyTorch kernel first for all attention on CUDA and ROCm GPUs, ahead of the `auto` order. That is never exclusive: a call the kernel cannot serve runs on the next kernel, and the log reports that once per node type and reason (not for the PiD decoder, whose attention is ranked the same but not reported). `math` materializes the full attention score matrix, so it is slow and needs much more memory, which the working-memory estimates of most model families do not reserve, so generations can run out of memory; it is meant for debugging. Images can differ slightly between kernels.<br>Valid values: `auto`, `sage`, `cudnn`, `flash`, `efficient`, `math`
        fp16_accumulation: Run the matrix multiplications of the SD1.5, SDXL and SDXL refiner UNet with float16 accumulation instead of float32 accumulation (PyTorch's `allow_fp16_accumulation`). Measured on an RTX 4090 with SDXL, a denoising step is 1.15-1.2x faster. Only models that run in float16 on NVIDIA GPUs are affected (SD1.5 and SDXL do on most GPUs); it is not applied to bf16 models, SD2, AMD (ROCm; measured no effect on an RX 9060 XT), CPU or Apple Silicon. Images at the same seed keep their composition but differ in fine detail, somewhat more than when only the attention kernel changes (23-41 dB against 27-46 dB PSNR). PyTorch's flag is process-wide, so other work in this process while an SD1.5/SDXL denoise runs (another session, a prompt-expansion model) also accumulates in float16 for that time.
        sd_vae_half_precision: The half-precision dtype in which the SD1.5/SDXL VAE nodes (Latents to Image, Image to Latents, Create Denoise Mask, Create Gradient Mask) run when they do not run in float32. The Invoke interface runs them in float32 unless VAE Precision is set to FP16, so the setting and the fallback act there once it is, and in workflows or API calls with fp32 off; under `bfloat16` that FP16 (and the metadata's vae_precision fp16) means bfloat16. `float16` is the more precise of the two, but some VAEs overflow in it, which produces black images. `bfloat16` has float32's range, so that overflow does not happen, and is slightly less precise (49-55 dB PSNR against float32 for SDXL VAE decodes; a whole 1440p two-pass workflow matched the float32 image at 31 dB). Its working memory equals float16's on NVIDIA; on AMD (MIOpen) shipped measurements show up to about 3x for decodes on Windows, about 1.5x for encodes, and about the same on Linux; it is not measured on older AMD GPUs such as the RX 6000 series. Runs as float32 on the CPU and on a device without bfloat16 hardware (NVIDIA GPUs before Ampere (RTX 30 series, A100)). With either value, a VAE that overflows in float16 on finite latents is rerun once in bfloat16 (float32 on the CPU and without bfloat16) and remembered until InvokeAI restarts, so later runs skip the failed attempt.<br>Valid values: `float16`, `bfloat16`
        force_tiled_decode: Whether to enable tiled VAE decode (reduces memory consumption with some performance penalty). A tiled decode is not pixel-identical to a single-pass one: a VAE decoder normalises and attends over the whole image, so the difference is spread across it rather than confined to the tile seams. Also tiles the encode. Read by the SD1.5/SDXL, FLUX.1, FLUX.2, Z-Image, Qwen-Image and Qwen-Image-2.1 VAE nodes, the Anima encode, the Z-Image control encode, the FLUX.2 reference images and the Krea-2 style reference; other model families ignore it.
        auto_tiled_decode: Decode large images in tiles when an untiled decode's estimated working memory would take most of the GPU's memory (FLUX.1, FLUX.2, Z-Image, Qwen-Image, Qwen-Image-2.1, Krea-2 and Wan decodes, and Qwen-Image-2.1 encodes). Turn off to decode untiled unless tiling is requested; the FLUX.1, FLUX.2 and Z-Image decodes then still retry tiled after running out of memory. Anima keeps tiling a decode too large for its GPU either way, because tiling is what makes that case fast there.
        vae_strips: Run untiled FLUX.2 VAE decodes and encodes in row strips on NVIDIA and AMD GPUs (FLUX.2, FLUX.3, ERNIE-Image, MOSS-Image and Ideogram 4 with a standalone VAE): the same image up to rounding, at about a quarter of the memory. Turn off only if strips cause a problem: the whole image then runs in one pass, which needs several times the memory. That can push the model out of VRAM and slow generations down, and large FLUX.2 decodes are tiled much sooner, on NVIDIA GPUs large FLUX.3 reference images too. Tiling changes the result slightly.
        pil_compress_level: The compress_level setting of PIL.Image.save(), used for PNG encoding. All settings are lossless. 0 = no compression, 1 = fastest with slightly larger filesize, 9 = slowest with smallest filesize. 1 is typically the best setting.
        max_queue_size: Maximum number of items in the session queue.
        session_queue_mode: Session queue mode. Use 'FIFO' for traditional first-in-first-out, or 'round_robin' to serve each user's jobs in turn. In single-user mode, FIFO is always used regardless of this setting.<br>Valid values: `FIFO`, `round_robin`
        clear_queue_on_startup: Empties session queue on startup. If true, disables `max_queue_history`.
        max_queue_history: Keep the last N completed, failed, and canceled queue items. Older items are deleted on startup. Set to 0 to prune all terminal items. Ignored if `clear_queue_on_startup` is true.
        allow_nodes: List of nodes to allow. Omit to allow all.
        deny_nodes: List of nodes to deny. Omit to deny none.
        node_cache_size: How many cached nodes to keep in memory.
        hashing_algorithm: Model hashing algorthim for model installs. 'blake3_multi' is best for SSDs. 'blake3_single' is best for spinning disk HDDs. 'random' disables hashing, instead assigning a UUID to models. Useful when using a memory db to reduce model installation time, or if you don't care about storing stable hashes for models. Alternatively, any other hashlib algorithm is accepted, though these are not nearly as performant as blake3.<br>Valid values: `blake3_multi`, `blake3_single`, `random`, `md5`, `sha1`, `sha224`, `sha256`, `sha384`, `sha512`, `blake2b`, `blake2s`, `sha3_224`, `sha3_256`, `sha3_384`, `sha3_512`, `shake_128`, `shake_256`
        remote_api_tokens: List of regular expression and token pairs used when downloading models from URLs. The download URL is tested against the regex, and if it matches, the token is provided in as a Bearer token.
        scan_models_on_startup: Scan the models directory on startup, registering orphaned models. This is typically only used in conjunction with `use_memory_db` for testing purposes.
        allow_private_download_urls: Allow the download queue to fetch from loopback, link-local and private-network addresses. Disabled by default so that a download URL cannot be used to reach services that are only reachable from the server. Enable this only if you install models from a mirror on your own network.
        download_proxy: Optional HTTP proxy for model downloads. The proxy must enforce the public-address policy because proxy-side DNS cannot be checked by InvokeAI.
        unsafe_disable_picklescan: UNSAFE. Disable the picklescan security check during model installation. Recommended only for development and testing purposes. This will allow arbitrary code execution during model installation, so should never be used in production.
        allow_unknown_models: Allow installation of models that we are unable to identify. If enabled, models will be marked as `unknown` in the database, and will not have any metadata associated with them. If disabled, unknown models will be rejected during installation. A folder of loose model files is refused even when this is enabled; install its files one by one.
        multiuser: Enable multiuser support (the default). Requires user authentication and authorization; the first visitor creates the administrator account. Set to false for single-user mode, which uses a default system account with administrator privileges and no sign-in: anyone who can reach the server then has full control of it. Single-user mode is deprecated.
        strict_password_checking: Enforce strict password requirements. When True, passwords must contain uppercase, lowercase, and numbers. When False (default), any password is accepted but its strength (weak/moderate/strong) is reported to the user.
        remember_me_token_days: Session lifetime in days for logins with "Remember me" checked. The lifetime is a sliding window: requests that change data renew it. Must be between 1 and 3650.
        image_index_enabled: Maintain a semantic embedding index of gallery images and videos, used by the image map and semantic search features.
        image_index_model: Name of the installed CLIP Vision or SigLIP model used to embed gallery images and video thumbnails. Changing the model discards embeddings computed by the previous model.
        image_index_device: Set to `cpu` to compute image embeddings on the CPU with a service-local copy of the model - avoids VRAM use and lets indexing run during generations. Any other value is ignored: embeddings otherwise run on the model cache's device, pausing while generations are in progress.
        image_index_batch_size: Number of gallery items embedded per batch by the image index worker.
        external_alibabacloud_api_key: API key for Alibaba Cloud DashScope image generation.
        external_alibabacloud_base_url: Base URL override for Alibaba Cloud DashScope image generation.
        external_atlascloud_api_key: API key for Atlas Cloud image generation.
        external_atlascloud_base_url: Base URL override for Atlas Cloud image generation.
        external_gemini_api_key: API key for Gemini image generation.
        external_minimax_api_key: API key for MiniMax image generation.
        external_minimax_base_url: Base URL override for MiniMax image generation.
        external_openai_api_key: API key for OpenAI image generation.
        external_gemini_base_url: Base URL override for Gemini image generation.
        external_openai_base_url: Base URL override for OpenAI image generation.
        external_seedream_api_key: API key for Seedream image generation.
        external_seedream_base_url: Base URL override for Seedream image generation.
        base_url: Public base path when running behind a reverse proxy under a sub-path, e.g. `/invoke`. Set only when the proxy PRESERVES the sub-path (the backend receives `/invoke/api/...`). Leave unset when the proxy strips the sub-path or when serving at the domain root.
        forwarded_allow_ips: Comma-separated list of IPs (or `*`) allowed to set X-Forwarded-* headers. Set to the reverse proxy's IP. Only used when `base_url` is set.
        http_compression_level: Compression level for gzipped HTTP API responses. 0 disables response compression entirely, 1 is fastest, 9 (the default) is smallest. Compression runs on the event loop and blocks the whole server while it works, and level 9 costs about 5.5x the time of level 1 for 0.4 percentage points of extra compression, so lowering this makes the app noticeably more responsive on large libraries. Set to 0 when a reverse proxy already compresses responses.
    """

    _root: Optional[Path] = PrivateAttr(default=None)
    _config_file: Optional[Path] = PrivateAttr(default=None)

    # fmt: off

    # INTERNAL
    schema_version:                 str = Field(default=CONFIG_SCHEMA_VERSION, description="Schema version of the config file. This is not a user-configurable setting.")
    # This is only used during v3 models.yaml migration
    legacy_models_yaml_path: Optional[Path] = Field(default=None,           description="Path to the legacy models.yaml file. This is not a user-configurable setting.")

    # WEB
    host:                           str = Field(default="127.0.0.1",        description="IP address to bind to. Use `0.0.0.0` to serve to your local network.")
    port:                           int = Field(default=9090,               description="Port to bind to.")
    allow_origins:            list[str] = Field(default=[],                 description="Allowed CORS origins.")
    allow_credentials:             bool = Field(default=True,               description="Allow CORS credentials.")
    allow_methods:            list[str] = Field(default=["*"],              description="Methods allowed for CORS.")
    allow_headers:            list[str] = Field(default=["*"],              description="Headers allowed for CORS.")
    ssl_certfile:        Optional[Path] = Field(default=None,               description="SSL certificate file for HTTPS. See https://www.uvicorn.dev/settings/#https.")
    ssl_keyfile:         Optional[Path] = Field(default=None,               description="SSL key file for HTTPS. See https://www.uvicorn.dev/settings/#https.")
    base_url:             Optional[str] = Field(default=None,               description="Public base path when running behind a reverse proxy under a sub-path, e.g. `/invoke`. Required when the proxy PRESERVES the sub-path (the backend receives `/invoke/api/...`); optional when the proxy strips it (set it anyway so openapi/docs URLs are correct). Leave unset when serving at the domain root. Normalized to a single leading slash with no trailing slash.")
    forwarded_allow_ips:            str = Field(default="127.0.0.1",        description="Comma-separated list of IPs (or `*`) allowed to set X-Forwarded-* headers. Set to the reverse proxy's IP. Only used when `base_url` is set.")
    http_compression_level:         int = Field(default=9, ge=0, le=9,       description="Compression level for gzipped HTTP API responses. 0 disables response compression entirely, 1 is fastest, 9 (the default) is smallest. Compression runs on the event loop and blocks the whole server while it works, and level 9 costs about 5.5x the time of level 1 for 0.4 percentage points of extra compression, so lowering this makes the app noticeably more responsive on large libraries. Set to 0 when a reverse proxy already compresses responses.")

    # MISC FEATURES
    show_donation_link:            bool = Field(default=True,               description="Show the Donate to InvokeAI link in the frontend menus.")
    log_tokenization:              bool = Field(default=False,              description="Enable logging of parsed prompt tokens.")
    patchmatch:                    bool = Field(default=True,               description="Enable patchmatch inpaint code.")

    # PATHS
    models_dir:                    Path = Field(default=Path("models"),     description="Path to the models directory.")
    convert_cache_dir:             Path = Field(default=Path("models/.convert_cache"), description="Path to the converted models cache directory (DEPRECATED, but do not delete because it is needed for migration from previous versions).")
    download_cache_dir:            Path = Field(default=Path("models/.download_cache"), description="Path to the directory that contains dynamically downloaded models.")
    legacy_conf_dir:               Path = Field(default=Path("configs"), description="Path to directory of legacy checkpoint config files.")
    db_dir:                        Path = Field(default=Path("databases"),  description="Path to InvokeAI databases directory.")
    db_url:                Optional[str] = Field(default=None,              description="URL of a MySQL 8.4+ or MariaDB 10.11+ database to use instead of the SQLite database in `db_dir`, e.g. `mariadb+pymysql://invokeai:password@db.example/invokeai`. Needs the `mysql` extra. One InvokeAI process uses a database at a time. Read at startup only.")
    db_synchronous:      DB_SYNCHRONOUS = Field(default="full", description="SQLite durability setting. `full`, the default and what InvokeAI has always used, flushes every commit to disk. `normal` acknowledges commits without waiting for that flush - measured at roughly 12x shorter commits on an SSD - and cannot corrupt the database under WAL, which is why it is refused, with a warning, when WAL is unavailable for the database file. What `normal` gives up is the most recent transactions on a power loss or OS crash: a just-written image record or queue status, not the image file itself.")
    outputs_dir:                   Path = Field(default=Path("outputs"),    description="Path to directory for outputs.")
    fonts_dir:                     Path = Field(default=Path("fonts"),      description="Path to directory for custom fonts.")
    fonts_storage_dir:             Path = Field(default=Path("fonts-uploaded"), description="Path to application-managed uploaded fonts.")
    max_font_upload_bytes:          int = Field(default=32 * 1024 * 1024, gt=0, le=128 * 1024 * 1024, description="Maximum size of one uploaded custom font in bytes.")
    max_font_library_bytes:         int = Field(default=1024 * 1024 * 1024, gt=0, le=16 * 1024 * 1024 * 1024, description="Maximum total size of uploaded custom fonts in bytes per account or shared library.")
    max_file_upload_size_bytes:     int = Field(default=DEFAULT_FILE_UPLOAD_MAX_BYTES, gt=0, le=1024 * 1024 * 1024, description="Maximum size in bytes of one managed file upload.")
    max_file_library_bytes:         int = Field(default=DEFAULT_FILE_LIBRARY_MAX_BYTES, gt=0, le=16 * 1024 * 1024 * 1024, description="Maximum total size in bytes of all managed files.")
    image_subfolder_strategy: IMAGE_SUBFOLDER_STRATEGY = Field(default="flat", description="Strategy for organizing images into subfolders. 'flat' stores all images in a single folder. 'date' organizes by YYYY/MM/DD. 'type' organizes by image category. 'hash' uses first 2 characters of UUID for filesystem performance.")
    custom_nodes_dir:              Path = Field(default=Path("nodes"),      description="Path to directory for custom nodes.")
    style_presets_dir:      Path = Field(default=Path("style_presets"),      description="Path to directory for style presets.")
    prompt_files_dir:              Path = Field(default=Path("prompt_files"), description="Path to the directory holding prompt list files readable by the Prompts from File node. The node cannot read outside this directory.")
    workflow_thumbnails_dir: Path = Field(default=Path("workflow_thumbnails"), description="Path to directory for workflow thumbnails.")

    # LOGGING
    log_handlers:             list[str] = Field(default=["console"],        description='Log handler. Valid options are "console", "file=<path>", "syslog=path|address:host:port", "http=<url>".')
    # note - would be better to read the log_format values from logging.py, but this creates circular dependencies issues
    log_format:              LOG_FORMAT = Field(default="color",            description='Log format. Use "plain" for text-only, "color" for colorized output, "legacy" for 2.3-style logging and "syslog" for syslog-style.')
    log_level:                LOG_LEVEL = Field(default="info",             description="Emit logging messages at this level or higher.")
    log_sql:                       bool = Field(default=False,              description="Log SQL queries. `log_level` must be `debug` for this to do anything. Extremely verbose.")
    log_level_network:        LOG_LEVEL = Field(default='warning',          description="Log level for network-related messages. 'info' and 'debug' are very verbose.")

    # Development
    use_memory_db:                 bool = Field(default=False,              description="Use in-memory database. Useful for development.")
    dev_reload:                    bool = Field(default=False,              description="Automatically reload when Python sources are changed. Does not reload node definitions.")
    profile_graphs:                bool = Field(default=False,              description="Enable graph profiling using `cProfile`.")
    profile_prefix:       Optional[str] = Field(default=None,               description="An optional prefix for profile output files.")
    profiles_dir:                  Path = Field(default=Path("profiles"),   description="Path to profiles output directory.")

    # CACHE
    max_cache_ram_gb:   Optional[float] = Field(default=None, gt=0,         description="For separate-memory systems, the maximum amount of CPU RAM to use for model caching in GB. On native integrated-CUDA platforms, this limits the shared host/CUDA memory pool used by the model cache. If unset, the limit will be configured automatically based on available memory. In most cases, it is recommended to leave this unset.")
    max_cache_vram_gb:  Optional[float] = Field(default=None, ge=0,         description="The amount of VRAM to use for model caching in GB. If unset, the limit will be configured based on the available VRAM and the device_working_mem_gb. In most cases, it is recommended to leave this unset.")
    reserve_vram_gb:              float = Field(default=0.0, ge=0,          description="The amount of VRAM (in GB) to subtract from the model cache's available memory budget. Defaults to 0.")
    log_memory_usage:              bool = Field(default=False,              description="If True, a memory snapshot will be captured before and after every model cache operation, and the result will be logged (at debug level). There is a time cost to capturing the memory snapshots, so it is recommended to only enable this feature if you are actively inspecting the model cache's behaviour.")
    model_cache_keep_alive_min:   float = Field(default=0, ge=0,            description="How long to keep models in cache after last use, in minutes. A value of 0 (the default) means models are kept in cache indefinitely. If no model generations occur within the timeout period, the model cache is cleared using the same logic as the 'Clear Model Cache' button.")
    device_working_mem_gb:        float = Field(default=3,                  description="The amount of working memory to keep available on the compute device (in GB). Has no effect if running on CPU. If you are experiencing OOM errors, try increasing this value.")
    enable_partial_loading:        bool = Field(default=True,               description="Enable partial loading of models. This enables models to run with reduced VRAM requirements (at the cost of slower speed) by streaming the model from RAM to VRAM as its used. In some edge cases, partial loading can cause models to run more slowly if they were previously being fully loaded into VRAM.")
    keep_ram_copy_of_weights:      Optional[bool] = Field(default=None,      description="Whether to keep a full RAM copy of a model's weights when the model is loaded in VRAM. If unset, Invoke disables the duplicate copy on integrated CUDA and keeps it on other devices. Keeping a RAM copy increases average RAM usage, but speeds up model switching and LoRA patching.")
    offload_on_architecture_switch: bool = Field(default=True,              description="When a session uses main models of another architecture than the previous one on the same GPU, move every model it does not use from VRAM to RAM before it runs. Models both sessions use stay. Switching back reloads the moved models from RAM, which costs a few seconds per switch when both architectures would have fit in VRAM together; turn this off if you alternate between such models.")
    clear_vram_after_session:      bool = Field(default=False,              description="After every queue item (each image of a batch), move models held in separate VRAM to RAM and return the freed memory to the GPU driver. Integrated CUDA can also unload the duplicate CUDA copy when keep_ram_copy_of_weights is enabled; the physical-memory effect is hardware-dependent and unverified. With no retained copy, or on CPU, MPS and integrated XPU, there is no separate device pool to free. The models stay cached in RAM; the next item reloads them from there, which costs a few seconds (more with keep_ram_copy_of_weights off). Turn this on if a generation that runs fine the first time runs out of memory, or slows down sharply because memory pressure rises when it is repeated.")
    fp8_compute:                   bool = Field(default=False,              description="Whether to request FP8 tensor-core matmuls for eligible published or scaled FP8 weights. Defaults to false. On loaders with the Weight Storage selector (Krea-2 and Z-Image single-file transformers, LTX-2 transformers), the storage choice decides what stays FP8 and this switch only selects how retained weights execute. On other FP8 loaders the switch also decides whether a published FP8 checkpoint stays packed: with it on and a device that passes the matmul check it does; with it off and legacy FP8 Storage off, the weights are folded to the compute dtype at load, which takes about twice the memory. Where the device or layer does not qualify, retained FP8 weights use the decoded path. The device matmul check runs once per device and can delay the first use. Native FP8 changes activation precision and can change images at a fixed seed. Partially resident FP8 weights can use different paths depending on residency, so repeatable results require full residency. Does not convert dense weights or select weight storage.")
    fp8_compute_full_precision_hints: bool = Field(default=True,            description="Whether to honor checkpoint `full_precision_matrix_mult` hints for FP8 compute. Defaults to true, leaving hinted layers on the decoded path. Set false to ignore those hints and request FP8 matmul for otherwise eligible layers, with possible quality impact. Applies only to FP8 and only when `fp8_compute` is enabled. INT8 and NVFP4 always keep a layer marked `full_precision_matrix_mult` on the decoded path, whatever this setting says.")
    int8_compute:                  bool = Field(default=False,              description="Whether to request INT8 tensor-core matmuls for eligible rotated ComfyUI `int8_tensorwise` layers (convrot, group size 256, not marked `full_precision_matrix_mult`), including rotated INT8 copies saved by Invoke. Defaults to false. Requires an NVIDIA GPU with compute capability 8.0 or newer, Triton and BF16 or FP16 activations. Other devices and ineligible layers use the decoded path. Activation quantization is per token and can change images at a fixed seed. First use tunes kernels by layer shape and token-count bucket, which can pause generation; results are cached on disk across restarts. Does not select weight storage or convert dense weights.")
    nvfp4_compute:                 bool = Field(default=False,              description="Whether to request native NVFP4 matmuls for eligible NVFP4 layers already installed by the loader. Defaults to false. Only BF16 inference on the default CUDA stream with one visible GPU qualifies on Blackwell SM 12.x (currently 12.0 and 12.1), with an OS, CPU architecture, PyTorch and CUDA build matching the NVFP4 Compute guide. InvokeAI checks for the platform-specific minimum driver at runtime. It uses decoded BF16/FP16 execution if the driver version is older, missing or malformed. Newer drivers have not all been tested directly. The setting also falls back automatically on other devices, for unsupported layers and for layers marked `full_precision_matrix_mult`. Quantized arithmetic can change images at a fixed seed. Activation scaling spans the logical batch. First use runs a device check and validates the first result for each new shape, and optional Triton compilation can add to that, which can pause generation. Does not select weight storage or convert dense weights.")
    async_weight_streaming:        bool = Field(default=False,              description="When a model is only partially loaded into VRAM, copy the weights it streams from RAM to the GPU asynchronously from page-locked RAM on a separate stream, overlapping with the computation, instead of one blocking copy per layer. Speeds up partially loaded models; images stay identical. Requires an NVIDIA or AMD (ROCm) GPU and keep_ram_copy_of_weights; falls back to the blocking copy automatically otherwise (Apple and Intel GPUs, the CPU, and GGUF or other specially quantized weights, which gain nothing from it). Copies in flight take up to about 384MB of VRAM; the model cache keeps that much free for them, so slightly less of such a model stays in VRAM. The RAM copy of the streamed weights is page-locked and stays locked while the model is in the cache, so models taking turns in VRAM lock it once (not swappable; at most 40% of physical RAM, where the weights of models not running are unlocked first); weights loaded from a file mapping are read into RAM when they are first locked. Has no effect on models that fit fully in VRAM.")
    # Deprecated CACHE configs
    ram:                Optional[float] = Field(default=None, gt=0,         description="DEPRECATED: This setting is no longer used. It has been replaced by `max_cache_ram_gb`, but most users will not need to use this config since automatic cache size limits should work well in most cases. This config setting will be removed once the new model cache behavior is stable.")
    vram:               Optional[float] = Field(default=None, ge=0,         description="DEPRECATED: This setting is no longer used. It has been replaced by `max_cache_vram_gb`, but most users will not need to use this config since automatic cache size limits should work well in most cases. This config setting will be removed once the new model cache behavior is stable.")
    lazy_offload:                  bool = Field(default=True,               description="DEPRECATED: This setting is no longer used. Lazy-offloading is enabled by default. This config setting will be removed once the new model cache behavior is stable.")

    # PyTorch Memory Allocator
    pytorch_cuda_alloc_conf: Optional[str] = Field(default=None,            description="Configure the Torch CUDA memory allocator. This will impact peak reserved VRAM usage and performance. Setting to \"backend:cudaMallocAsync\" works well on many systems. The optimal configuration is highly dependent on the system configuration (device type, VRAM, CUDA driver version, etc.), so must be tuned experimentally. Unset on a ROCm build of PyTorch on Windows, \"expandable_segments:True\" is used.")

    # DEVICE
    device:                      str = Field(default="auto",                description="Preferred execution device. `auto` will choose the device depending on the hardware platform and the installed torch capabilities.<br>Valid values: `auto`, `cpu`, `cuda`, `mps`, `xpu`, `cuda:N`, `xpu:N` (where N is a device number)", pattern=r"^(auto|cpu|mps|xpu(:\d+)?|cuda(:\d+)?)$")
    generation_devices: Union[Literal["auto"], list[str]] = Field(default="auto", description="Devices to use for parallel generation. `auto` (the default) uses every available GPU, except an integrated GPU next to a discrete one, running one generation session per GPU concurrently and distributing jobs fairly across users — unless the legacy `device` setting is pinned to a specific device, in which case `auto` uses only that device (preserving configs that pinned `device` before multi-GPU support existed). Provide an explicit list (e.g. `[cuda:0, cuda:1]`) to use specific devices regardless of `device`, or a single-device list (e.g. `[cuda:0]`) to run serially. On systems without a GPU, `auto` resolves to the single `cpu`/`mps` device.<br>Valid values: `auto`, or a list whose entries are each `cpu`, `cuda`, `mps`, `xpu`, `cuda:N`, or `xpu:N` (where N is a device number)")
    offload_text_encoders_to_idle_gpus: bool = Field(default=True,          description="When running on multiple GPUs, load text encoders onto a currently-idle GPU instead of the one running the denoise pipeline. This avoids churning the denoise model in and out of VRAM to make room for the encoder, and lets a cached encoder be reused across generations. Has no effect unless at least two `generation_devices` are configured and a GPU is idle; under full load encoders run on the session's own GPU as before.")
    precision:                PRECISION = Field(default="auto",             description="Floating point precision. `float16` will consume half the memory of `float32` but produce slightly lower-quality images. The `auto` setting will guess the proper precision based on your video card and operating system.")
    rocm_aotriton_experimental: ROCM_AOTRITON = Field(default="auto",  description="Use AOTriton's fused (flash and memory-efficient) attention kernels on AMD GPUs that PyTorch marks experimental for them, such as the RX 7600/7700/7800 series, Ryzen AI 300/Max and the RX 9060 series, by setting TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL. Without them, attention on those GPUs runs on the slower math kernel, which also needs far more memory. `auto` turns them on only with a ROCm 10 build of PyTorch, and only when every GPU used for generation is one they were measured correct on (so far gfx1200, the RX 9060 series); `on` and `off` decide for any build and GPU. A TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL value already set in the environment takes precedence. Has no effect on other GPUs.")

    # GENERATION
    sequential_guidance:           bool = Field(default=False,              description="Whether to calculate guidance in serial instead of in parallel, lowering memory requirements.")
    noise_dtype:            NOISE_DTYPE = Field(default="float32",          description="The dtype seeded noise is drawn in for SD1.5/SDXL, SD3, FLUX.1, FLUX.2, CogView4 and the Z-Image seed variance enhancer. `float32` draws the same noise on every platform. `float16` is the half-precision draw of earlier versions: on macOS it keeps the images your seeds gave before this update; on Windows and Linux both values give (nearly) the same images, and images made before the update cannot be reproduced there.")
    wan_memory_optimization:       bool = Field(default=False,              description="Enable experimental Wan memory optimizations at the cost of slower generation.")
    pid_memory_optimization:       bool = Field(default=False,              description="Enable experimental PiD decode memory optimizations. Roughly halves the peak activation memory of a PiD decode; in exchange the decoded image changes slightly, because neither the chunked pixel pathway nor the float32 sampler intermediates are bit-exact with the default path.")
    tiny_autoencoder_previews:     bool = Field(default=False,              description="Render denoising previews with an installed Tiny AutoEncoder instead of the linear latent projection. Install the matching Tiny AutoEncoder starter model; families without one keep linear previews. A preview costs a few tens of ms and up to about 1.1 GB of transient VRAM on an RTX 4090 (image decoders 0.15-0.65 GB, Wan video windows up to 1.1 GB); a TAE that does not fit in VRAM next to the running model can instead run on the CPU (its `Decode previews on CPU` setting in the model manager): previews are capped at 512 px there and a frame takes about 0.3-0.4 s (TAESDXL, TAEF2), 0.8-1.1 s (TAEW2.1, one frame) or 1.0-1.9 s (Wan two-frame window) on a Ryzen 9 7900 with 8 threads in float32, so previews update less often.")
    attention_type:      ATTENTION_TYPE = Field(default="auto",             description="Attention type.")
    attention_slice_size: ATTENTION_SLICE_SIZE = Field(default="auto",      description='Slice size, valid when attention_type=="sliced".')
    attention_backend: ATTENTION_BACKEND = Field(default="auto",       description="Attention kernel for the attention inside diffusion models. `auto` uses PyTorch's exact SDPA kernels ranked flash, cuDNN, memory-efficient, math, taking the first one the GPU and build support for each call; it never selects a quantized one. `sage` uses SageAttention 2 for the models listed in the SageAttention docs: faster, most at high resolutions and for video, but quantized, so images differ slightly from `auto` at the same seed. SageAttention is installed separately and needs an NVIDIA GPU with compute capability 8.0 or newer; masked attention, text encoders and VAEs keep PyTorch SDPA. `cudnn`, `flash`, `efficient` and `math` rank that PyTorch kernel first for all attention on CUDA and ROCm GPUs, ahead of the `auto` order. That is never exclusive: a call the kernel cannot serve runs on the next kernel, and the log reports that once per node type and reason (not for the PiD decoder, whose attention is ranked the same but not reported). `math` materializes the full attention score matrix, so it is slow and needs much more memory, which the working-memory estimates of most model families do not reserve, so generations can run out of memory; it is meant for debugging. Images can differ slightly between kernels.")
    fp16_accumulation:             bool = Field(default=False,              description="Run the matrix multiplications of the SD1.5, SDXL and SDXL refiner UNet with float16 accumulation instead of float32 accumulation (PyTorch's `allow_fp16_accumulation`). Measured on an RTX 4090 with SDXL, a denoising step is 1.15-1.2x faster. Only models that run in float16 on NVIDIA GPUs are affected (SD1.5 and SDXL do on most GPUs); it is not applied to bf16 models, SD2, AMD (ROCm; measured no effect on an RX 9060 XT), CPU or Apple Silicon. Images at the same seed keep their composition but differ in fine detail, somewhat more than when only the attention kernel changes (23-41 dB against 27-46 dB PSNR). PyTorch's flag is process-wide, so other work in this process while an SD1.5/SDXL denoise runs (another session, a prompt-expansion model) also accumulates in float16 for that time.")
    sd_vae_half_precision: SD_VAE_HALF_PRECISION = Field(default="float16", description="The half-precision dtype in which the SD1.5/SDXL VAE nodes (Latents to Image, Image to Latents, Create Denoise Mask, Create Gradient Mask) run when they do not run in float32. The Invoke interface runs them in float32 unless VAE Precision is set to FP16, so the setting and the fallback act there once it is, and in workflows or API calls with fp32 off; under `bfloat16` that FP16 (and the metadata's vae_precision fp16) means bfloat16. `float16` is the more precise of the two, but some VAEs overflow in it, which produces black images. `bfloat16` has float32's range, so that overflow does not happen, and is slightly less precise (49-55 dB PSNR against float32 for SDXL VAE decodes; a whole 1440p two-pass workflow matched the float32 image at 31 dB). Its working memory equals float16's on NVIDIA; on AMD (MIOpen) shipped measurements show up to about 3x for decodes on Windows, about 1.5x for encodes, and about the same on Linux. Runs as float32 on the CPU and on a device without bfloat16 hardware (NVIDIA GPUs before Ampere (RTX 30 series, A100)). With either value, a VAE that overflows in float16 on finite latents is rerun once in bfloat16 (float32 on the CPU and without bfloat16) and remembered until InvokeAI restarts, so later runs skip the failed attempt.")
    force_tiled_decode:            bool = Field(default=False,              description="Whether to enable tiled VAE decode (reduces memory consumption with some performance penalty). A tiled decode is not pixel-identical to a single-pass one: a VAE decoder normalises and attends over the whole image, so the difference is spread across it rather than confined to the tile seams. Also tiles the encode. Read by the SD1.5/SDXL, FLUX.1, FLUX.2, Z-Image, Qwen-Image and Qwen-Image-2.1 VAE nodes, the Anima encode, the Z-Image control encode, the FLUX.2 reference images and the Krea-2 style reference; other model families ignore it.")
    auto_tiled_decode:             bool = Field(default=True,               description="Decode large images in tiles when an untiled decode's estimated working memory would take most of the GPU's memory (FLUX.1, FLUX.2, Z-Image, Qwen-Image, Qwen-Image-2.1, Krea-2 and Wan decodes, and Qwen-Image-2.1 encodes). Turn off to decode untiled unless tiling is requested; the FLUX.1, FLUX.2 and Z-Image decodes then still retry tiled after running out of memory. Anima keeps tiling a decode too large for its GPU either way, because tiling is what makes that case fast there.")
    vae_strips:                    bool = Field(default=True,               description="Run untiled FLUX.2 VAE decodes and encodes in row strips on NVIDIA and AMD GPUs (FLUX.2, FLUX.3, ERNIE-Image, MOSS-Image and Ideogram 4 with a standalone VAE): the same image up to rounding, at about a quarter of the memory. Turn off only if strips cause a problem: the whole image then runs in one pass, which needs several times the memory. That can push the model out of VRAM and slow generations down, and large FLUX.2 decodes are tiled much sooner, on NVIDIA GPUs large FLUX.3 reference images too. Tiling changes the result slightly.")
    pil_compress_level:             int = Field(default=1,                  description="The compress_level setting of PIL.Image.save(), used for PNG encoding. All settings are lossless. 0 = no compression, 1 = fastest with slightly larger filesize, 9 = slowest with smallest filesize. 1 is typically the best setting.")
    max_queue_size:                 int = Field(default=10000, gt=0,        description="Maximum number of items in the session queue.")
    session_queue_mode: SESSION_QUEUE_MODE = Field(default="round_robin",   description="Session queue mode. Use 'FIFO' for strict first-in-first-out, or 'round_robin' to serve each user's jobs in turn. In round-robin mode, priority orders each user's own jobs, but the user rotation takes precedence: one user's high-priority job does not preempt another user's turn. In single-user mode, jobs are served in submission order either way — except that on multi-GPU systems the default 'round_robin' allows same-priority jobs to be reordered slightly so a freed GPU prefers jobs whose models it already has loaded. Set 'FIFO' to disable that reordering and enforce strict submission order.")
    clear_queue_on_startup:        bool = Field(default=False,              description="Empties session queue on startup. If true, disables `max_queue_history`.")
    max_queue_history:      Optional[int] = Field(default=None, ge=0,        description="Keep the last N completed, failed, and canceled queue items. Older items are deleted on startup. Set to 0 to prune all terminal items. Ignored if `clear_queue_on_startup` is true.")

    # NODES
    allow_nodes:    Optional[list[str]] = Field(default=None,               description="List of nodes to allow. Omit to allow all.")
    deny_nodes:     Optional[list[str]] = Field(default=None,               description="List of nodes to deny. Omit to deny none.")
    node_cache_size:                int = Field(default=512,                description="How many cached nodes to keep in memory.")

    # MODEL INSTALL
    hashing_algorithm: HASHING_ALGORITHMS = Field(default="blake3_single",  description="Model hashing algorthim for model installs. 'blake3_multi' is best for SSDs. 'blake3_single' is best for spinning disk HDDs. 'random' disables hashing, instead assigning a UUID to models. Useful when using a memory db to reduce model installation time, or if you don't care about storing stable hashes for models. Alternatively, any other hashlib algorithm is accepted, though these are not nearly as performant as blake3.")
    remote_api_tokens: Optional[list[URLRegexTokenPair]] = Field(default=None, description="List of regular expression and token pairs used when downloading models from URLs. The download URL is tested against the regex, and if it matches, the token is provided in as a Bearer token.")
    scan_models_on_startup:        bool = Field(default=False,              description="Scan the models directory on startup, registering orphaned models. This is typically only used in conjunction with `use_memory_db` for testing purposes.")
    allow_private_download_urls:   bool = Field(default=False,              description="Allow the download queue to fetch from loopback, link-local and private-network addresses. Disabled by default so that a download URL cannot be used to reach services that are only reachable from the server. Enable this only if you install models from a mirror on your own network.")
    download_proxy:                Optional[str] = Field(default=None,      description="Optional HTTP proxy for model downloads. The proxy must enforce the public-address policy because proxy-side DNS cannot be checked by InvokeAI.")
    unsafe_disable_picklescan:     bool = Field(default=False,              description="UNSAFE. Disable the picklescan security check during model installation. Recommended only for development and testing purposes. This will allow arbitrary code execution during model installation, so should never be used in production.")
    allow_unknown_models:          bool = Field(default=True,              description="Allow installation of models that we are unable to identify. If enabled, models will be marked as `unknown` in the database, and will not have any metadata associated with them. If disabled, unknown models will be rejected during installation. A folder of loose model files is refused even when this is enabled; install its files one by one.")

    # REMOTE WORKERS
    remote_workers_enabled: bool = Field(
        default=False, description="Enable Remote Workers on this instance. Disabled by default; applies independently of authentication and destination policy."
    )
    remote_worker_auto_transfer_enabled: bool = Field(
        default=False, description="Permit automatic Remote Worker model transfers to and from this instance. Requires remote_workers_enabled. Disabled by default."
    )
    remote_worker_security_mode: RemoteWorkerSecurityMode = Field(
        default="restricted",
        description="Restricted requires an explicit allowlist. Trusted LAN permits private LAN workers when the allowlist is empty; enable only on trusted installations.",
    )
    remote_worker_allowed_urls: list[str] = Field(default_factory=list, description="Exact administrator-approved Remote Worker base URLs. Empty denies all destinations in restricted mode and permits eligible LAN destinations in trusted_lan mode.")
    remote_worker_hostname_addresses: dict[str, list[str]] = Field(default_factory=dict, description="Explicit IP address pins for approved Remote Worker hostnames.")
    remote_worker_max_concurrent_lanes: int = Field(default=16, ge=1, description="Maximum number of concurrent remote execution lanes on this primary server.")

    remote_worker_allowed_transfer_hosts: list[str] = Field(
        default_factory=list,
        description="Approved primary hosts for incoming temporary Remote Worker model transfers. Empty denies transfers in restricted mode; Trusted LAN permits eligible private hosts.",
    )

    remote_worker_model_transfer_host: str = Field(
        default="", description="Administrator-controlled advertised model transfer host; empty uses automatic IPv4 routing."
    )

    # MULTIUSER
    multiuser:                     bool = Field(default=True,               description="Enable multiuser support (the default). Requires user authentication and authorization; the first visitor creates the administrator account. Set to false for single-user mode, which uses a default system account with administrator privileges and no sign-in: anyone who can reach the server then has full control of it. Single-user mode is deprecated.")
    strict_password_checking:      bool = Field(default=False,              description="Enforce strict password requirements. When True, passwords must contain uppercase, lowercase, and numbers. When False (default), any password is accepted but its strength (weak/moderate/strong) is reported to the user.")
    remember_me_token_days:         int = Field(default=30, ge=1, le=3650,    description='Session lifetime in days for logins with "Remember me" checked. The lifetime is a sliding window: requests that change data renew it. Must be between 1 and 3650.')

    # IMAGE INDEX
    image_index_enabled:           bool = Field(default=True,               description="Maintain a semantic embedding index of gallery images and videos, used by the image map and semantic search features.")
    image_index_model:              str = Field(default="DFN2B-CLIP-ViT-L-14-39B", description="Name of the installed CLIP Vision or SigLIP model used to embed gallery images and video thumbnails. Changing the model discards embeddings computed by the previous model.")
    image_index_device:   Optional[str] = Field(default=None,               description="Set to `cpu` to compute image embeddings on the CPU with a service-local copy of the model - avoids VRAM use and lets indexing run during generations. Any other value is ignored: embeddings otherwise run on the model cache's device, pausing while generations are in progress.")
    image_index_batch_size:         int = Field(default=8, gt=0,            description="Number of gallery items embedded per batch by the image index worker.")

    # EXTERNAL PROVIDERS
    external_alibabacloud_api_key: Optional[str] = Field(default=None, description="API key for Alibaba Cloud DashScope image generation.")
    external_alibabacloud_base_url: Optional[str] = Field(
        default=None, description="Base URL override for Alibaba Cloud DashScope image generation."
    )
    external_atlascloud_api_key: Optional[str] = Field(
        default=None, description="API key for Atlas Cloud image generation."
    )
    external_atlascloud_base_url: Optional[str] = Field(
        default=None, description="Base URL override for Atlas Cloud image generation."
    )
    external_gemini_api_key: Optional[str] = Field(default=None, description="API key for Gemini image generation.")
    external_minimax_api_key: Optional[str] = Field(default=None, description="API key for MiniMax image generation.")
    external_minimax_base_url: Optional[str] = Field(
        default=None, description="Base URL override for MiniMax image generation."
    )
    external_openai_api_key: Optional[str] = Field(default=None, description="API key for OpenAI image generation.")
    external_gemini_base_url: Optional[str] = Field(
        default=None, description="Base URL override for Gemini image generation."
    )
    external_openai_base_url: Optional[str] = Field(
        default=None, description="Base URL override for OpenAI image generation."
    )
    external_seedream_api_key: Optional[str] = Field(
        default=None, description="API key for Seedream image generation."
    )
    external_seedream_base_url: Optional[str] = Field(
        default=None, description="Base URL override for Seedream image generation."
    )

    # fmt: on

    model_config = SettingsConfigDict(env_prefix="INVOKEAI_", env_ignore_empty=True)

    @model_validator(mode="after")
    def validate_remote_worker_policy(self) -> "InvokeAIAppConfig":
        if not self.remote_workers_enabled:
            return self

        from invokeai.app.util.remote_worker_security import (
            TransferSourcePolicy,
            WorkerDestinationPolicy,
            canonical_model_transfer_host,
        )

        WorkerDestinationPolicy(
            self.remote_worker_allowed_urls,
            self.remote_worker_hostname_addresses,
            mode=self.remote_worker_security_mode,
        )
        TransferSourcePolicy(
            self.remote_worker_allowed_transfer_hosts,
            self.remote_worker_hostname_addresses,
            mode=self.remote_worker_security_mode,
        )
        host = canonical_model_transfer_host(self.remote_worker_model_transfer_host)
        if host != self.remote_worker_model_transfer_host:
            self.remote_worker_model_transfer_host = host
        return self

    @field_validator("generation_devices")
    @classmethod
    def validate_generation_devices(cls, v: Union[str, list[str]]) -> Union[str, list[str]]:
        if v == "auto":
            return v
        # A non-"auto" string would otherwise be iterated character-by-character below (rejecting
        # 'c' from "cuda:0"), producing a confusing error. Require an explicit list instead.
        if isinstance(v, str):
            raise ValueError(
                f"Invalid generation_devices value '{v}'. Use 'auto' or a list of devices, e.g. ['cuda:0', 'cuda:1']."
            )
        if len(v) == 0:
            raise ValueError("generation_devices cannot be an empty list. Use 'auto' or a list of devices.")
        pattern = re.compile(r"^(cpu|mps|xpu(:\d+)?|cuda(:\d+)?)$")
        for device in v:
            if not pattern.match(device):
                raise ValueError(
                    f"Invalid generation device '{device}'. Valid values are 'auto', 'cpu', 'mps', 'cuda', 'cuda:N', "
                    "'xpu', or 'xpu:N'."
                )
        return v

    @field_validator("rocm_aotriton_experimental", mode="before")
    @classmethod
    def validate_rocm_aotriton_experimental(cls, v: object) -> object:
        # YAML 1.1 reads an unquoted `on` or `off` as a boolean, and unquoted is how the setting gets written.
        if isinstance(v, bool):
            return "on" if v else "off"
        return v

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: Optional[str]) -> Optional[str]:
        """Normalize the reverse-proxy base path: ensure a single leading slash, no trailing slash.

        Empty values and a bare `/` normalize to `None` (feature disabled).

        Reject base paths whose first segment collides with a real route prefix (`/api`, `/ws`, ...):
        such a value silently bricks the server in both proxy styles (the sub-path rewrite and
        Starlette's own `root_path` stripping fight over the same prefix), with no hint at the cause,
        so we fail fast instead.
        """
        if v is None:
            return None
        v = v.strip().strip("/")
        if not v:
            return None
        first_segment = v.split("/")[0]
        if first_segment in RESERVED_BASE_URL_PREFIXES:
            raise ValueError(f"base_url must not start with reserved path segment '/{first_segment}'")
        return f"/{v}"

    def update_config(self, config: dict[str, Any] | InvokeAIAppConfig, clobber: bool = True) -> None:
        """Updates the config, overwriting existing values.

        Args:
            config: A dictionary of config settings, or instance of `InvokeAIAppConfig`. If an instance of \
                `InvokeAIAppConfig`, only the explicitly set fields will be merged into the singleton config.
            clobber: If `True`, overwrite existing values. If `False`, only update fields that are not already set.
        """

        if isinstance(config, dict):
            new_config = _ConfigFileFragment.model_validate(config)
        else:
            new_config = config

        updates = {
            field_name: getattr(new_config, field_name)
            for field_name in new_config.model_fields_set
            if clobber or field_name not in self.model_fields_set
        }
        if (
            updates.get("remote_workers_enabled", self.remote_workers_enabled)
            and {
                "remote_workers_enabled",
                "remote_worker_allowed_urls",
                "remote_worker_hostname_addresses",
                "remote_worker_security_mode",
                "remote_worker_allowed_transfer_hosts",
                "remote_worker_model_transfer_host",
            }
            & updates.keys()
        ):
            # Validate the effective policy before mutating the config, including activation and environment overrides.
            candidate = self.model_copy(update=updates)
            # A persisted file fragment can defer validation until it is merged into the runtime config.
            InvokeAIAppConfig.validate_remote_worker_policy(candidate)
            if (
                "remote_worker_model_transfer_host" in updates
                or candidate.remote_worker_model_transfer_host != self.remote_worker_model_transfer_host
            ):
                updates["remote_worker_model_transfer_host"] = candidate.remote_worker_model_transfer_host
        for field_name, value in updates.items():
            setattr(self, field_name, value)

    def write_file(self, dest_path: Path, as_example: bool = False) -> None:
        """Write the current configuration to file. This will overwrite the existing file.

        A `meta` stanza is added to the top of the file, containing metadata about the config file. This is not stored in the config object.

        Args:
            dest_path: Path to write the config to.
        """
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w") as file:
            # Meta fields should be written in a separate stanza - skip legacy_models_yaml_path
            meta_dict = self.model_dump(mode="json", include={"schema_version"})

            # User settings
            config_dict = self.model_dump(
                mode="json",
                exclude_unset=False if as_example else True,
                exclude_defaults=False if as_example else True,
                exclude_none=True if as_example else False,
                exclude={"schema_version", "legacy_models_yaml_path"},
            )
            # Older releases default to single-user mode, so always state the choice: a rollback then keeps sign-in on.
            config_dict["multiuser"] = self.multiuser

            if as_example:
                file.write("# This is an example file with default and example settings.\n")
                file.write("# You should not copy this whole file into your config.\n")
                file.write("# Only add the settings you need to change to your config file.\n\n")
            file.write("# Internal metadata - do not edit:\n")
            file.write(yaml.dump(meta_dict, sort_keys=False))
            file.write("\n")
            file.write("# Put user settings here - see https://invoke.ai/configuration/invokeai-yaml/:\n")
            if len(config_dict) > 0:
                file.write(yaml.dump(config_dict, sort_keys=False))

    def _resolve(self, partial_path: Path) -> Path:
        return (self.root_path / partial_path).resolve()

    @property
    def root_path(self) -> Path:
        """Path to the runtime root directory, resolved to an absolute path."""
        if self._root:
            root = Path(self._root).expanduser().absolute()
        else:
            root = self.find_root().expanduser().absolute()
        self._root = root  # insulate ourselves from relative paths that may change
        return root.resolve()

    @property
    def config_file_path(self) -> Path:
        """Path to invokeai.yaml, resolved to an absolute path.."""
        resolved_path = self._resolve(self._config_file or INIT_FILE)
        assert resolved_path is not None
        return resolved_path

    @property
    def api_keys_file_path(self) -> Path:
        """Path to api_keys.yaml, resolved to an absolute path.."""
        resolved_path = self._resolve(API_KEYS_FILE)
        assert resolved_path is not None
        return resolved_path

    @property
    def outputs_path(self) -> Optional[Path]:
        """Path to the outputs directory, resolved to an absolute path.."""
        return self._resolve(self.outputs_dir)

    @property
    def fonts_path(self) -> Path:
        """Path to the custom fonts directory, resolved to an absolute path."""
        return self._resolve(self.fonts_dir)

    @property
    def fonts_storage_path(self) -> Path:
        """Path to application-managed uploaded fonts, resolved to an absolute path."""
        return self._resolve(self.fonts_storage_dir)

    @property
    def db_path(self) -> Path:
        """Path to the invokeai.db file, resolved to an absolute path.."""
        db_dir = self._resolve(self.db_dir)
        assert db_dir is not None
        return db_dir / DB_FILE

    @property
    def legacy_conf_path(self) -> Path:
        """Path to directory of legacy configuration files (e.g. v1-inference.yaml), resolved to an absolute path.."""
        return self._resolve(self.legacy_conf_dir)

    @property
    def models_path(self) -> Path:
        """Path to the models directory, resolved to an absolute path.."""
        return self._resolve(self.models_dir)

    @property
    def style_presets_path(self) -> Path:
        """Path to the style presets directory, resolved to an absolute path.."""
        return self._resolve(self.style_presets_dir)

    @property
    def prompt_files_path(self) -> Path:
        """Path to the prompt list files directory, resolved to an absolute path."""
        return self._resolve(self.prompt_files_dir)

    @property
    def workflow_thumbnails_path(self) -> Path:
        """Path to the workflow thumbnails directory, resolved to an absolute path.."""
        return self._resolve(self.workflow_thumbnails_dir)

    @property
    def convert_cache_path(self) -> Path:
        """Path to the converted cache models directory, resolved to an absolute path.."""
        return self._resolve(self.convert_cache_dir)

    @property
    def download_cache_path(self) -> Path:
        """Path to the downloaded models directory, resolved to an absolute path.."""
        return self._resolve(self.download_cache_dir)

    @property
    def custom_nodes_path(self) -> Path:
        """Path to the custom nodes directory, resolved to an absolute path.."""
        custom_nodes_path = self._resolve(self.custom_nodes_dir)
        assert custom_nodes_path is not None
        return custom_nodes_path

    @property
    def profiles_path(self) -> Path:
        """Path to the graph profiles directory, resolved to an absolute path.."""
        return self._resolve(self.profiles_dir)

    @staticmethod
    def find_root() -> Path:
        """Choose the runtime root directory when not specified on command line or init file."""
        if os.environ.get("INVOKEAI_ROOT"):
            root = Path(os.environ["INVOKEAI_ROOT"])
        elif venv := os.environ.get("VIRTUAL_ENV", None):
            root = Path(venv).parent.resolve()
        else:
            root = Path("~/invokeai").expanduser().resolve()
        return root


class DefaultInvokeAIAppConfig(InvokeAIAppConfig):
    """A version of `InvokeAIAppConfig` that does not automatically parse any settings from environment variables
    or any file.

    This is useful for writing out a default config file.

    Note that init settings are set if provided.
    """

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


class _ConfigFileFragment(DefaultInvokeAIAppConfig):
    """Type-check partial settings; validate the remote policy only after the effective config is assembled."""

    @model_validator(mode="after")
    def validate_remote_worker_policy(self) -> "InvokeAIAppConfig":
        return self


def migrate_v3_config_dict(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Migrate a v3 config dictionary to a v4.0.0.

    Args:
        config_dict: A dictionary of settings from a v3 config file.

    Returns:
        An `InvokeAIAppConfig` config dict.

    """
    parsed_config_dict: dict[str, Any] = {}
    for _category_name, category_dict in config_dict["InvokeAI"].items():
        for k, v in category_dict.items():
            # `outdir` was renamed to `outputs_dir` in v4
            if k == "outdir":
                parsed_config_dict["outputs_dir"] = v
            # `max_cache_size` was renamed to `ram` some time in v3, but both names were used
            if k == "max_cache_size" and "ram" not in category_dict:
                parsed_config_dict["ram"] = v
            # `max_vram_cache_size` was renamed to `vram` some time in v3, but both names were used
            if k == "max_vram_cache_size" and "vram" not in category_dict:
                parsed_config_dict["vram"] = v
            # autocast was removed in v4.0.1
            if k == "precision" and v == "autocast":
                parsed_config_dict["precision"] = "auto"
            if k == "conf_path":
                parsed_config_dict["legacy_models_yaml_path"] = v
            if k == "legacy_conf_dir":
                # The old default for this was "configs/stable-diffusion" ("configs\stable-diffusion" on Windows).
                if v == "configs/stable-diffusion" or v == "configs\\stable-diffusion":
                    # If if the incoming config has the default value, skip
                    continue
                elif Path(v).name == "stable-diffusion":
                    # Else if the path ends in "stable-diffusion", we assume the parent is the new correct path.
                    parsed_config_dict["legacy_conf_dir"] = str(Path(v).parent)
                else:
                    # Else we do not attempt to migrate this setting
                    parsed_config_dict["legacy_conf_dir"] = v
            elif k in InvokeAIAppConfig.model_fields:
                # skip unknown fields
                parsed_config_dict[k] = v
    parsed_config_dict["schema_version"] = "4.0.0"
    return parsed_config_dict


def migrate_v4_0_0_to_4_0_1_config_dict(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Migrate v4.0.0 config dictionary to a v4.0.1 config dictionary

    Args:
        config_dict: A dictionary of settings from a v4.0.0 config file.

    Returns:
        A config dict with the settings migrated to v4.0.1.
    """
    parsed_config_dict: dict[str, Any] = copy.deepcopy(config_dict)
    # precision "autocast" was replaced by "auto" in v4.0.1
    if parsed_config_dict.get("precision") == "autocast":
        parsed_config_dict["precision"] = "auto"
    parsed_config_dict["schema_version"] = "4.0.1"
    return parsed_config_dict


def migrate_v4_0_1_to_4_0_2_config_dict(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Migrate v4.0.1 config dictionary to a v4.0.2 config dictionary.

    Args:
        config_dict: A dictionary of settings from a v4.0.1 config file.

    Returns:
        An config dict with the settings migrated to v4.0.2.
    """
    parsed_config_dict: dict[str, Any] = copy.deepcopy(config_dict)
    # convert_cache was removed in 4.0.2
    parsed_config_dict.pop("convert_cache", None)
    parsed_config_dict["schema_version"] = "4.0.2"
    return parsed_config_dict


def migrate_v4_0_2_to_4_0_3_config_dict(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Migrate v4.0.2 config dictionary to a v4.0.3 config dictionary.

    Args:
        config_dict: A dictionary of settings from a v4.0.2 config file.

    Returns:
        A config dict with the settings migrated to v4.0.3.
    """
    parsed_config_dict: dict[str, Any] = copy.deepcopy(config_dict)
    parsed_config_dict["schema_version"] = "4.0.3"
    return parsed_config_dict


def load_and_migrate_config(config_path: Path, *, defer_remote_policy: bool = False) -> DefaultInvokeAIAppConfig:
    """Load and migrate a config file to the latest version, without applying environment overrides.

    Args:
        config_path: Path to the config file.
        defer_remote_policy: Read persisted settings for a merge or edit without validating an inactive policy.
            The effective enabled runtime policy must be validated before use.

    Returns:
        An instance of `InvokeAIAppConfig` with the loaded and migrated settings.
    """
    assert config_path.suffix == ".yaml"
    with open(config_path, "rt", encoding=locale.getpreferredencoding()) as file:
        loaded_config_dict: dict[str, Any] = yaml.safe_load(file)

    assert isinstance(loaded_config_dict, dict)

    migrated = False
    if "InvokeAI" in loaded_config_dict:
        migrated = True
        loaded_config_dict = migrate_v3_config_dict(loaded_config_dict)  # pyright: ignore [reportUnknownArgumentType]
    if loaded_config_dict["schema_version"] == "4.0.0":
        migrated = True
        loaded_config_dict = migrate_v4_0_0_to_4_0_1_config_dict(loaded_config_dict)
    if loaded_config_dict["schema_version"] == "4.0.1":
        migrated = True
        loaded_config_dict = migrate_v4_0_1_to_4_0_2_config_dict(loaded_config_dict)
    if loaded_config_dict["schema_version"] == "4.0.2":
        migrated = True
        loaded_config_dict = migrate_v4_0_2_to_4_0_3_config_dict(loaded_config_dict)

    if migrated:
        shutil.copy(config_path, config_path.with_suffix(".yaml.bak"))

    try:
        config_type = _ConfigFileFragment if defer_remote_policy else DefaultInvokeAIAppConfig
        config = config_type.model_validate(loaded_config_dict)
        assert config.schema_version == CONFIG_SCHEMA_VERSION, (
            f"Invalid schema version, expected {CONFIG_SCHEMA_VERSION}: {config.schema_version}"
        )
        if migrated:
            config.write_file(config_path)
        return config
    except Exception as e:
        if migrated:
            shutil.copy(config_path.with_suffix(".yaml.bak"), config_path)
            raise RuntimeError(f"Failed to load and migrate config file {config_path}: {e}") from e
        raise RuntimeError(f"Failed to load config file {config_path}: {e}") from e


def load_external_api_keys(api_keys_file_path: Path) -> dict[str, str]:
    """Load external provider config (API keys and base URLs) from a dedicated YAML file."""
    if not api_keys_file_path.exists():
        return {}

    with open(api_keys_file_path, "rt", encoding=locale.getpreferredencoding()) as file:
        loaded_api_keys: Any = yaml.safe_load(file)

    if loaded_api_keys is None:
        return {}

    if not isinstance(loaded_api_keys, dict):
        raise RuntimeError(f"Failed to load api keys file {api_keys_file_path}: expected a mapping")

    parsed_api_keys: dict[str, str] = {}
    for field_name in EXTERNAL_PROVIDER_CONFIG_FIELDS:
        value = loaded_api_keys.get(field_name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise RuntimeError(
                f"Failed to load api keys file {api_keys_file_path}: value for '{field_name}' must be a string"
            )
        stripped_value = value.strip()
        if stripped_value:
            parsed_api_keys[field_name] = stripped_value

    return parsed_api_keys


def ensure_fonts_dir(fonts_path: Path) -> None:
    fonts_readme_path = fonts_path / "README.txt"

    try:
        fonts_path.mkdir(parents=True, exist_ok=True)
        if not fonts_readme_path.exists():
            with open(fonts_readme_path, "wt", encoding="utf-8") as f:
                f.write(
                    "Custom fonts folder for InvokeAI text tools.\n\n"
                    "Place your font files in this folder (or subfolders).\n"
                    "Supported formats: .ttf, .otf, .woff, .woff2\n"
                )
    except OSError:
        logger.warning("Unable to initialize fonts directory at %s", fonts_path, exc_info=True)


def ensure_prompt_files_dir(prompt_files_path: Path) -> None:
    prompt_files_readme_path = prompt_files_path / "README.txt"

    try:
        prompt_files_path.mkdir(parents=True, exist_ok=True)
        if not prompt_files_readme_path.exists():
            with open(prompt_files_readme_path, "wt", encoding="utf-8") as f:
                f.write(
                    "Prompt list files for the InvokeAI 'Prompts from File' node.\n\n"
                    "Place UTF-8 text files, one prompt per line, in this folder (or subfolders).\n"
                    "The node's file_path input is relative to this folder: a file saved as\n"
                    "'lists/fantasy.txt' here is addressed as 'lists/fantasy.txt'.\n\n"
                    "The node cannot read files outside this folder. In multi-user mode it is\n"
                    "restricted to administrators, because this folder is shared by all accounts -\n"
                    "non-admins should use wildcards, which are per-account, instead.\n"
                )
    except OSError:
        logger.warning("Unable to initialize prompt files directory at %s", prompt_files_path, exc_info=True)


def load_config_from_root(root: Path, config_file: Optional[Path] = None) -> InvokeAIAppConfig:
    """The config of the install at `root`, from the environment and its `invokeai.yaml` (or `config_file`, as the
    server's `--config`) as `get_config` reads them, for the maintenance scripts. Unlike `get_config` it writes no
    example or default config file and copies no legacy model configs; like it, it migrates an `invokeai.yaml` of an
    older schema. An explicit `config_file` must exist; only the root's own `invokeai.yaml` may be absent, which gives
    the defaults. Once a file is there it is read without a catch: a file removed in between, or a failing backup
    during migration, raises instead of yielding the defaults, which would open another database."""
    config = InvokeAIAppConfig()
    config._root = root
    config._config_file = config_file
    path = config.config_file_path
    if config_file is None and not path.exists():
        return config
    defer_remote_policy = "remote_workers_enabled" in config.model_fields_set and not config.remote_workers_enabled
    config.update_config(load_and_migrate_config(path, defer_remote_policy=defer_remote_policy), clobber=False)
    return config


def _state_multiuser_in_config_file(config_path: Path, multiuser: bool) -> None:
    """Append `multiuser` to a config file that does not state it, leaving the existing text untouched."""
    # Older releases default to single-user mode, so state the choice once: a rollback then keeps sign-in on.
    encoding = locale.getpreferredencoding()
    try:
        text = config_path.read_text(encoding=encoding)
        settings = yaml.safe_load(text)
        if not isinstance(settings, dict) or "multiuser" in settings:
            return
        addition = ("" if text.endswith("\n") else "\n") + yaml.safe_dump({"multiuser": multiuser})
        try:
            safe = yaml.safe_load(text + addition) == {**settings, "multiuser": multiuser}
        except yaml.YAMLError:
            safe = False
        if safe:
            with open(config_path, "at", encoding=encoding) as file:
                file.write(addition)
            return
        reason = "appending a line would change how the file reads"
    except OSError as e:
        reason = str(e)
    logger.warning(
        "Unable to add the multiuser setting to %s (%s); an older release would start without sign-in",
        config_path,
        reason,
    )


@lru_cache(maxsize=1)
def get_config() -> InvokeAIAppConfig:
    """Get the global singleton app config.

    When first called, this function:
    - Creates a config object. `pydantic-settings` handles merging of settings from environment variables, but not the init file.
    - Retrieves any provided CLI args from the InvokeAIArgs class. It does not _parse_ the CLI args; that is done in the main entrypoint.
    - Sets the root dir, if provided via CLI args.
    - Logs in to HF if there is no valid token already.
    - Copies all legacy configs to the legacy conf dir (needed for conversion from ckpt to diffusers).
    - Reads and merges in settings from the config file if it exists, else writes out a default config file.

    On subsequent calls, the object is returned from the cache.
    """
    # This object includes environment variables, as parsed by pydantic-settings
    config = InvokeAIAppConfig()
    env_fields_set = set(config.model_fields_set)

    args = InvokeAIArgs.args

    # This flag serves as a proxy for whether the config was retrieved in the context of the full application or not.
    # If it is False, we should just return a default config and not set the root, log in to HF, etc.
    if not InvokeAIArgs.did_parse:
        return config

    # Set CLI args
    if root := getattr(args, "root", None):
        config._root = Path(root)
    if config_file := getattr(args, "config_file", None):
        config._config_file = Path(config_file)

    # Create the example config file, with some extra example values provided
    example_config = DefaultInvokeAIAppConfig()
    example_config.remote_api_tokens = [
        URLRegexTokenPair(url_regex="cool-models.com", token="my_secret_token"),
        URLRegexTokenPair(url_regex="nifty-models.com", token="some_other_token"),
    ]
    example_config.write_file(config.config_file_path.with_suffix(".example.yaml"), as_example=True)

    # Copy all legacy configs only if needed
    # We know `__path__[0]` is correct here
    configs_src = Path(model_configs.__path__[0])  # pyright: ignore [reportUnknownMemberType, reportUnknownArgumentType, reportAttributeAccessIssue]
    dest_path = config.legacy_conf_path

    # Create destination (we don't need to check for existence)
    dest_path.mkdir(parents=True, exist_ok=True)

    # Compare directories recursively
    comparison = filecmp.dircmp(configs_src, dest_path)
    need_copy = any(
        [
            comparison.left_only,  # Files exist only in source
            comparison.diff_files,  # Files that differ
            comparison.common_funny,  # Files that couldn't be compared
        ]
    )

    if need_copy:
        # Get permissions from destination directory
        dest_mode = dest_path.stat().st_mode

        # Copy directory tree
        shutil.copytree(configs_src, dest_path, dirs_exist_ok=True)

        # Set permissions on copied files to match destination directory
        dest_path.chmod(dest_mode)
        for p in dest_path.glob("**/*"):
            p.chmod(dest_mode)

    if config.config_file_path.exists():
        defer_remote_policy = "remote_workers_enabled" in env_fields_set and not config.remote_workers_enabled
        config_from_file = load_and_migrate_config(config.config_file_path, defer_remote_policy=defer_remote_policy)
        _state_multiuser_in_config_file(config.config_file_path, config_from_file.multiuser)
        # Clobbering here will overwrite any settings that were set via environment variables
        config.update_config(config_from_file, clobber=False)
    else:
        # We should never write env vars to the config file
        default_config = DefaultInvokeAIAppConfig()
        default_config.write_file(config.config_file_path, as_example=False)

    ensure_fonts_dir(config.fonts_path)
    ensure_prompt_files_dir(config.prompt_files_path)

    api_keys_from_file = load_external_api_keys(config.api_keys_file_path)
    if api_keys_from_file:
        # API keys file should take precedence over invokeai.yaml, but not over environment variables.
        api_keys_to_apply = {key: value for key, value in api_keys_from_file.items() if key not in env_fields_set}
        if api_keys_to_apply:
            config.update_config(api_keys_to_apply, clobber=True)

    return config
