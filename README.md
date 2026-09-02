# AzureML Video Generation w/ Comfyui

<img width="1670" height="1420" alt="image" src="https://github.com/user-attachments/assets/d8e3b158-f214-4136-8ecf-08b3a1a3df18" />

This repo vendors ComfyUI under `src/` and keeps the AzureML submit/runtime helpers under `azureml/`.

## Repo Layout

- `src/`: ComfyUI app, vendored custom nodes, local models, inputs, outputs
- `azureml/`: workflow profiles, AzureML packaging, submission scripts, local submit portal
- `deploy/`: container packaging for the submit portal

Important local paths:

- Models: `src/models/`
- Inputs: `src/input/`
- Outputs: `src/output/`
- Blueprint workflows: `src/blueprints/`
- LTX custom nodes: `src/custom_nodes/ComfyUI-LTXVideo/`

Large model binaries are not checked in. The repo ignores `*.safetensors`, so keep local model files under `src/models/...`.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
cd src
python main.py
```

## Workflow Profiles

The repo now ships four submission profiles:

- `ltx`
  - Workflow: `azureml/workflows/ltx_2_first_last_ttp_workflow.json`
  - Defaults: `768x512`, `24 fps`, required start and end images
  - AzureML environment name: `comfyui-ltx-cu128`
- `ltx_i2v`
  - Workflow: `src/blueprints/Image to Video (LTX-2.3).json`
  - Defaults: `1280x720`, `25 fps`, required reference image
  - AzureML environment name: `comfyui-ltx-cu128`
- `wan`
  - Workflow: `azureml/workflows/image_to_video_wan22_i2v_api.json`
  - Defaults: `768x768`, `16 fps`, required reference image
  - AzureML environment name: `comfyui-wan-cu128`
- `minimax_h3`
  - Workflow: `azureml/workflows/image_to_video_minimax_h3_api.json`
  - Defaults: `736x416`, `24 fps`, 56 frames, required first frame, native stereo audio
  - AzureML environment name: `comfyui-minimax-h3-cu128`
  - Starts ComfyUI with low-VRAM mode, aggressive model offload, and 2 GiB reserved VRAM
  - Deployment guide: [`docs/minimax-h3.md`](docs/minimax-h3.md)

`python azureml/web_submit.py` exposes all four profiles and the video gallery defaults to completed LTX jobs.

## AzureML Job Submission

`azureml/register_and_submit.py` is the direct CLI entry point and `azureml/web_submit.py` is a thin portal over the same submit backend. Both end up creating one AzureML command job with mounted code, models, and generated outputs; the portal uploads the workflow input images to blob storage before submission.
For the LTX workflow, the primary text field is exposed as `CLIP Text Encode (Prompt)` in the portal, and the CLI accepts `--clip-text-encode-prompt` as an alias of `--positive-prompt`.
The current tested LTX AzureML path is:

- workflow `azureml/workflows/ltx_2_first_last_ttp_workflow.json`
- remote code snapshot mounted through `--code-path`
- minimal registered `custom_model` bundle containing only the workflow-required LTX files
- base runtime environment `azureml:comfyui-ltx-cu128:20260521201834` on `wannd40spot`

`azureml/build_ltx_preloaded_image.sh` still exists for image-baked LTX models, but on `wannd40spot` the mounted workflow bundle plus the base runtime is the recommended path until the preloaded image is rebuilt and revalidated.

```mermaid
flowchart LR
    CLI["CLI<br/>azureml/register_and_submit.py"] --> Submit["AzureML submit backend<br/>create_job_submission(...)"]
    Portal["Portal<br/>azureml/web_submit.py"] --> Upload["Upload workflow input images<br/>to Blob storage<br/>and mint SAS URLs"]
    Upload --> Submit
    Code["Code input<br/>workspaceblobstore/.../code/&lt;version&gt;/"] --> Submit
    Models["Models input<br/>workspaceblobstore/.../models/&lt;profile&gt;/&lt;version&gt;/<br/>or auto-staged from src/models"] --> Submit
    Env["Environment<br/>azureml:comfyui-&lt;profile&gt;-cu128:&lt;version&gt;"] --> Submit
    Submit --> Job["AzureML command job"]
    Job --> Runner["Runner<br/>bootstrap_ltx_and_run.py or run_workflow_job.py"]
    Runner --> Output["Outputs<br/>workspaceblobstore/azureml/&lt;job-name&gt;/generated/"]
```

Detailed commands, remote asset layout, and portal overrides are documented in `azureml/README.md`.

## Local Model Files

### WAN 2.2

Required files for the WAN image-to-video workflow:

- `src/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`
- `src/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`
- `src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`
- `src/models/vae/wan_2.1_vae.safetensors`

```bash
mkdir -p src/models/diffusion_models src/models/text_encoders src/models/vae

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" \
  -o "src/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors" \
  -o "src/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  -o "src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
  -o "src/models/vae/wan_2.1_vae.safetensors"
```

### LTX 2

Required files for the default LTX submission workflow when you auto-stage from local `src/models/`:

- `src/models/checkpoints/ltx-2-19b-dev.safetensors`
- `src/models/latent_upscale_models/ltx-2-spatial-upscaler-x2-1.0.safetensors`
- `src/models/text_encoders/gemma_3_12B_it.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-distilled-lora-384.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-ic-lora-detailer.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-dolly-in.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-dolly-left.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-dolly-out.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-dolly-right.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-jib-down.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-jib-up.safetensors`
- `src/models/loras/LTX2/ltx-2-19b-lora-camera-control-static.safetensors`

The AzureML LTX bootstrapper can download this exact model set automatically inside the job if your mounted models root does not already contain them, but the current working AzureML path is to register these files as a minimal mounted workflow bundle instead.

### MiniMax H3

The H3 workflow deliberately uses the pruned FP8 diffusion model on the CUDA 12.8 image, rather than the CUDA 13-oriented INT8 ConvRot variant. Download its minimal four-file bundle with:

```bash
python azureml/context/download_model_manifest.py \
  --manifest azureml/minimax_h3_model_manifest.json \
  --output-root src/models
```

This installs the diffusion model under `diffusion_models/`, the NVFP4 Qwen3-VL encoder under `text_encoders/`, and the video/audio VAEs under `vae/`. The files total about 42 GB, so keep them in a mounted, profile-specific AzureML model asset rather than the code snapshot.

For the verified AzureML topology, exact filenames, submission command, output download instructions, and private-network troubleshooting, see [`docs/minimax-h3.md`](docs/minimax-h3.md). Use the VNet-attached `wannd40spotpe` compute target for MiniMax jobs; the legacy `wannd40spot` cluster is not attached to the workspace/storage private-endpoint network.

## AzureML Model Layout

To avoid bundling model families into the same remote asset, publish them to separate datastore roots:

- `azureml://datastores/workspaceblobstore/paths/codex/comfyui/models/wan/<version>/`
- `azureml://datastores/workspaceblobstore/paths/codex/comfyui/models/ltx/<version>/`
- `azureml://datastores/workspaceblobstore/paths/codex/comfyui/models/minimax-h3/<version>/`

The AzureML helpers also support staging only the files referenced by the selected workflow when you omit `--models-path`.

## Notes

- `azureml/web_submit.py` reads `azureml/.current_version` and `azureml/.latest_env_version` by default.
- On `wannd40spot`, override LTX away from the shared preloaded environment default and use `azureml:comfyui-ltx-cu128:20260521201834` until the preloaded LTX image is rebuilt.
- `azureml/README.md` covers AzureML submission, remote layout, and portal usage.
- `deploy/README.md` covers the ACI-hosted submit portal.
