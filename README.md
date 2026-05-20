# cui_vid

This repo keeps the ComfyUI app under `src/` and the AzureML submission helpers under `azureml/`.

If you want the full upstream ComfyUI documentation, see `src/README.md`.
If you want the AzureML submission details, see `azureml/README.md`.

## Repo Layout

- `src/`: ComfyUI app code, local models, inputs, and outputs
- `azureml/`: AzureML workflows, packaging, and submission scripts

Important local paths:

- Models: `src/models/`
- Input files: `src/input/`
- Output files: `src/output/`

The large model binaries are not stored in git. Download them into `src/models/...`.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
cd src
python main.py
```

## Model Downloads

The repo already includes the config YAMLs in `src/models/configs/`. For the WAN workflows in this repo, you mainly need the large model binaries in:

- `src/models/diffusion_models/`
- `src/models/text_encoders/`
- `src/models/vae/`

Create the folders if needed:

```bash
mkdir -p src/models/diffusion_models src/models/text_encoders src/models/vae
```

If you prefer downloading in a browser, use the same URLs below and save each file to the listed destination path.

### Web Submit / Image-to-Video

The default `python azureml/web_submit.py` flow uses `azureml/workflows/image_to_video_wan22_i2v_api.json`.

Required files:

- `src/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`
- `src/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`
- `src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`
- `src/models/vae/wan_2.1_vae.safetensors`

Download with `curl`:

```bash
curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" \
  -o "src/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors" \
  -o "src/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  -o "src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
  -o "src/models/vae/wan_2.1_vae.safetensors"
```

### AzureML Text-to-Video Job

The default `python azureml/register_and_submit.py` flow uses `azureml/workflows/text_to_video_wan22_5b_api.json`.

Required files:

- `src/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`
- `src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`
- `src/models/vae/wan2.2_vae.safetensors`

Download with `curl`:

```bash
curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" \
  -o "src/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  -o "src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

curl -L "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors" \
  -o "src/models/vae/wan2.2_vae.safetensors"
```

## Notes

- `src/models/` and `src/output/` are gitignored at the repo root.
- If you already keep models somewhere else, wire them in through `src/extra_model_paths.yaml.example`.
- `azureml/web_submit.py` uses `azureml/.current_version` and `azureml/.latest_env_version` as its default remote snapshot references.
