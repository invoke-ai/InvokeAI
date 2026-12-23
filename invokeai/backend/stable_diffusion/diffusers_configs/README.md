# Bundled diffusers configs

Maintainer notes, not shipped. A pipeline folder holds a source repo's `model_index.json` and the JSON files of every component it lists, copied unchanged, minus `safety_checker` (diffusers' `from_single_file` never loads it). A ControlNet folder holds the repo's `config.json`. `bundled_diffusers_configs.py` serves them to single-file checkpoints and ControlNets.

| Folder | Source repo | Revision | License |
| --- | --- | --- | --- |
| `stable-diffusion-v1-5--stable-diffusion-v1-5` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` | creativeml-openrail-m |
| `stable-diffusion-v1-5--stable-diffusion-inpainting` | `stable-diffusion-v1-5/stable-diffusion-inpainting` | `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` | creativeml-openrail-m |
| `sd2-community--stable-diffusion-2-1` | `sd2-community/stable-diffusion-2-1` | `bb2154823665391b4fb29b0b9cf82a198964ee05` | openrail++ |
| `sd2-community--stable-diffusion-2-inpainting` | `sd2-community/stable-diffusion-2-inpainting` | `5f74973cbb64c8568780732c17f43eb269d63a0d` | openrail++ |
| `stabilityai--stable-diffusion-xl-base-1.0` | `stabilityai/stable-diffusion-xl-base-1.0` | `462165984030d82259a11f4367a4eed129e94a7b` | openrail++ |
| `diffusers--stable-diffusion-xl-1.0-inpainting-0.1` | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | `115134f363124c53c7d878647567d04daf26e41e` | openrail++ |
| `stabilityai--stable-diffusion-xl-refiner-1.0` | `stabilityai/stable-diffusion-xl-refiner-1.0` | `5d4cfe854c9a9a87939ff3653551c2b3c99a4356` | openrail++ |
| `lllyasviel--control_v11p_sd15_canny` | `lllyasviel/control_v11p_sd15_canny` | `115a470d547982438f70198e353a921996e2e819` | openrail |
| `diffusers--controlnet-canny-sdxl-1.0` | `diffusers/controlnet-canny-sdxl-1.0` | `eb115a19a10d14909256db740ed109532ab1483c` | openrail++ |
| `diffusers--controlnet-canny-sdxl-1.0-mid` | `diffusers/controlnet-canny-sdxl-1.0-mid` | `4d3e948836782759082d16985b139cfcae06109d` | openrail++ |
| `diffusers--controlnet-canny-sdxl-1.0-small` | `diffusers/controlnet-canny-sdxl-1.0-small` | `edd85f64c5f87dfb6d73762949d9daca16389518` | openrail++ |

`sd2-community/*` mirror the deleted `stabilityai/stable-diffusion-2-1` and `stabilityai/stable-diffusion-2-inpainting` repos.

Every tokenizer here uses CLIP's vocabulary and merges byte for byte (verified for all of them), which the loader adds from `invokeai/backend/clip/tokenizer` when it stages a folder.
