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

The repo now ships two submission profiles:

- `ltx`
  - Workflow: `src/blueprints/Text to Video (LTX-2.3).json`
  - Defaults: `960x544`, `24 fps`, optional reference image
  - AzureML environment name: `comfyui-ltx-cu128`
- `wan`
  - Workflow: `azureml/workflows/image_to_video_wan22_i2v_api.json`
  - Defaults: `768x768`, `16 fps`, required reference image
  - AzureML environment name: `comfyui-wan-cu128`

`python azureml/web_submit.py` now exposes a model selector and the video gallery defaults to completed LTX jobs.

## AzureML Job Submission

`azureml/register_and_submit.py` is the direct CLI entry point and `azureml/web_submit.py` is a thin portal over the same submit backend. Both end up creating one AzureML command job with mounted code, models, and generated outputs; the portal adds an optional blob upload step for the reference image.

```mermaid
flowchart LR
    CLI["CLI<br/>azureml/register_and_submit.py"] --> Submit["AzureML submit backend<br/>create_job_submission(...)"]
    Portal["Portal<br/>azureml/web_submit.py"] --> Upload["Upload reference image<br/>(optional) to Blob storage<br/>and mint SAS URL"]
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

### LTX 2.3

Required files for the default LTX 2.3 submission workflow:

- `src/models/checkpoints/ltx-2.3-22b-dev.safetensors`
- `src/models/loras/ltxv/ltx2/ltx-2.3-22b-distilled-lora-384-1.1.safetensors`
- `src/models/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors`
- `src/models/text_encoders/comfy_gemma_3_12B_it.safetensors`

The workflow also reuses `ltx-2.3-22b-dev.safetensors` for the audio VAE loader, so you do not need a second checkpoint copy.

```bash
mkdir -p src/models/checkpoints src/models/loras/ltxv/ltx2 src/models/latent_upscale_models src/models/text_encoders

curl -L "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-dev.safetensors" \
  -o "src/models/checkpoints/ltx-2.3-22b-dev.safetensors"

curl -L "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384-1.1.safetensors" \
  -o "src/models/loras/ltxv/ltx2/ltx-2.3-22b-distilled-lora-384-1.1.safetensors"

curl -L "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors" \
  -o "src/models/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
```

For the Gemma text encoder, install it through ComfyUI Manager or place the exported ComfyUI-compatible file at:

- `src/models/text_encoders/comfy_gemma_3_12B_it.safetensors`

## AzureML Model Layout

To avoid bundling both model families into the same remote asset, publish them to separate datastore roots:

- `azureml://datastores/workspaceblobstore/paths/codex/comfyui/models/wan/<version>/`
- `azureml://datastores/workspaceblobstore/paths/codex/comfyui/models/ltx/<version>/`

The AzureML helpers also support staging only the files referenced by the selected workflow when you omit `--models-path`.

## Notes

- `azureml/web_submit.py` reads `azureml/.current_version` and `azureml/.latest_env_version` by default.
- `azureml/README.md` covers AzureML submission, remote layout, and portal usage.
- `deploy/README.md` covers the ACI-hosted submit portal.
