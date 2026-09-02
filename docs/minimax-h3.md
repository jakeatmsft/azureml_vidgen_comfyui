# MiniMax H3 on AzureML

This solution runs [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) as an image-to-video workflow with native stereo audio. The AzureML profile is `minimax_h3`, and the API workflow is `azureml/workflows/image_to_video_minimax_h3_api.json`.

## Workflow defaults

- Required input: one first-frame image
- Output: MP4 video with native stereo audio
- Resolution: `736x416`
- Length: 56 frames at 24 fps
- Batch size: 1
- Sampling: 20 steps, `res_multistep`, `simple`
- Memory flags: `--lowvram --disable-smart-memory --reserve-vram 2`

These defaults are intentionally conservative for `STANDARD_ND40RS_V2`. Increase resolution, duration, or batch size one at a time and monitor GPU memory before raising another value.

## Required model bundle

The workflow references exactly four files:

| ComfyUI folder | File |
| --- | --- |
| `diffusion_models/` | `minimax_h3_fl2va_pruned_fp8_scaled.safetensors` |
| `text_encoders/` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| `vae/` | `minimax_h3_video_vae_fp16.safetensors` |
| `vae/` | `minimax_h3_audio_vae_fp32.safetensors` |

Download the exact bundle declared by the repository manifest:

```bash
python azureml/context/download_model_manifest.py \
  --manifest azureml/minimax_h3_model_manifest.json \
  --output-root src/models
```

The bundle is about 42 GB. Keep it out of the code snapshot and mount it as a profile-specific AzureML `custom_model` asset. The pruned FP8 diffusion model is the CUDA 12.8-compatible choice for the current runtime; do not substitute the CUDA 13 INT8 ConvRot build on this cluster. The NVFP4 Qwen3-VL encoder does not require a Blackwell GPU.

## Submit an image-to-video job

The current private-network compute target is `wannd40spotpe`. It matches the original ND40 spot cluster but is attached to `ml-vnet`.

```bash
export VERSION=<code-version>
export H3_ENV_VERSION=<environment-version>
export H3_MODEL_VERSION=<model-version>
export CODE_PREFIX=codex/comfyui/code/$VERSION

python azureml/register_and_submit.py \
  --profile minimax_h3 \
  --version "$VERSION" \
  --environment-id "azureml:comfyui-minimax-h3-cu128:$H3_ENV_VERSION" \
  --code-path "azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --models-path "azureml:comfyui-minimax-h3-models:$H3_MODEL_VERSION" \
  --models-asset-kind model \
  --compute wannd40spotpe \
  --positive-prompt "the subject turns toward camera; audio: soft wind and synchronized footsteps" \
  --input-image-url "<signed-image-url>" \
  --input-image-filename input.png \
  --stream
```

If the four files already exist under local `src/models/`, omit `--models-path` and keep `--models-asset-kind model`; the submitter will build the minimal model asset from the workflow references. With private-only workspace storage, run that staging operation from a host with routing and private DNS access to `ml-vnet`.

## Private networking

The verified deployment uses:

- VNet: `ml-vnet`
- Compute subnet: `aml-compute` (`10.0.2.0/24`)
- Private-endpoint subnet: `aml-private-endpoints` (`10.0.1.0/24`)
- Compute: `wannd40spotpe`
- Workspace private endpoint: `sc1ml1-workspace-pe`
- Storage endpoints: `sc1mlstorage-blob-pe` and `sc1mlstorage-file-pe`
- Private DNS zones: `privatelink.api.azureml.ms`, `privatelink.notebooks.azure.net`, `privatelink.blob.core.windows.net`, and `privatelink.file.core.windows.net`

The compute identity needs `AcrPull` on the workspace registry and `Storage Blob Data Contributor` on the workspace storage account. Storage public access is disabled, so the compute and any upload/download host must resolve the storage hostname to its private endpoint and have a route into the VNet.

The workspace private endpoint is active. Workspace public access currently remains enabled because the existing `adls-read-batch` endpoint prevents AzureML from disabling it; migrate or remove that endpoint before enforcing private-only workspace access.

## Outputs

Generated files are written under:

```text
azureml://datastores/workspaceblobstore/paths/azureml/<job-name>/generated/
```

From a VNet-connected host, download only the generated output with:

```bash
az ml job download \
  --resource-group sc1-ml1 \
  --workspace-name sc1ml1 \
  --name <job-name> \
  --output-name generated \
  --download-path ./azureml-job-output
```

Running this command from outside the VNet returns `AuthorizationFailure` even with valid Azure RBAC because the storage network perimeter rejects the connection.

## Troubleshooting

- `Failed to mount ... INPUT_repo`: verify the compute uses `aml-compute`, the Blob private endpoint is approved, and the Blob private DNS zone is linked to `ml-vnet`.
- `AuthorizationFailure` while downloading: use a VPN, peered host, or temporary transfer host inside `ml-vnet`.
- `fatal: couldn't find remote ref 95d755cd`: shallow fetches require the full revision `95d755cd8107a72258d452b5d3657273d571f07d`; normally prefer the mounted repository snapshot instead of cloning at job startup.
- CUDA out-of-memory: retain the profile's low-VRAM flags, 736x416 resolution, 56-frame length, and batch size 1.

