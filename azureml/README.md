# AzureML Commands

This workspace blocks AML's default local staging flow with `KeyBasedAuthenticationNotPermitted`. Use direct blob uploads with `--auth-mode login`, then submit jobs from remote datastore URIs.

Set the target compute once for the helper scripts and CLI examples:

```bash
export AZUREML_COMPUTE=<your-azureml-compute-name>
```

Build and register the image-backed environment:

```bash
VERSION=$(date -u +%Y%m%d%H%M%S)

az acr build \
  --registry sc1mlcr \
  --image comfyui-wan:$VERSION \
  --file azureml/context/Dockerfile \
  azureml/context

python - <<'PY'
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment
from azure.identity import AzureCliCredential
import os

version = os.environ["VERSION"]
client = MLClient(
    AzureCliCredential(),
    "6025ba02-1dfd-407f-b358-88f811c7c7aa",
    "sc1-ml1",
    "sc1ml1",
)
env = Environment(
    name="comfyui-wan-cu128",
    version=version,
    image=f"sc1mlcr.azurecr.io/comfyui-wan:{version}",
    description="ComfyUI Wan workflow environment built from azureml/context.",
)
created = client.environments.create_or_update(env)
print(created.id)
PY
```

Upload code and the minimal WAN model set to `workspaceblobstore`:

```bash
CODE_PREFIX=codex/comfyui/code/$VERSION
MODELS_PREFIX=codex/comfyui/models/$VERSION
CONTAINER=azureml-blobstore-a2f597f4-1a31-4e25-9c39-aa7e2d3b6df0
ACCOUNT=sc1mlworkspace1687429816

rsync -a --exclude-from=.amlignore ./ azureml/.upload_code/repo/
cp azureml/context/requirements-azureml-runtime.txt azureml/.upload_code/repo/azureml/context/

az storage blob upload-batch \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination "$CONTAINER" \
  --destination-path "$CODE_PREFIX" \
  --source azureml/.upload_code/repo \
  --overwrite true

az storage blob upload \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --container-name "$CONTAINER" \
  --name "$CODE_PREFIX/azureml/extra_model_paths.yaml" \
  --file azureml/extra_model_paths.yaml \
  --overwrite true

az storage blob upload-batch \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination "$CONTAINER" \
  --destination-path "$MODELS_PREFIX/configs" \
  --source src/models/configs \
  --overwrite true

az storage blob upload \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --container-name "$CONTAINER" \
  --name "$MODELS_PREFIX/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" \
  --file src/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors \
  --overwrite true

az storage blob upload \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --container-name "$CONTAINER" \
  --name "$MODELS_PREFIX/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  --file src/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
  --overwrite true

az storage blob upload \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --container-name "$CONTAINER" \
  --name "$MODELS_PREFIX/vae/wan2.2_vae.safetensors" \
  --file src/models/vae/wan2.2_vae.safetensors \
  --overwrite true
```

If the model files are publicly downloadable, prefer server-side copy so the data never passes through the local machine:

```bash
UNET_URL=$(curl -I -L --max-redirs 5 -o /dev/null -s -w '%{url_effective}' \
  https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors)
TEXT_URL=$(curl -I -L --max-redirs 5 -o /dev/null -s -w '%{url_effective}' \
  https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors)
VAE_URL=$(curl -I -L --max-redirs 5 -o /dev/null -s -w '%{url_effective}' \
  https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors)

az storage blob copy start \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination-container "$CONTAINER" \
  --destination-blob "$MODELS_PREFIX/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" \
  --source-uri "$UNET_URL"

az storage blob copy start \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination-container "$CONTAINER" \
  --destination-blob "$MODELS_PREFIX/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  --source-uri "$TEXT_URL"

az storage blob copy start \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination-container "$CONTAINER" \
  --destination-blob "$MODELS_PREFIX/vae/wan2.2_vae.safetensors" \
  --source-uri "$VAE_URL"
```

Submit a job from the remote code and models paths:

```bash
python azureml/register_and_submit.py \
  --version "$VERSION" \
  --environment-name comfyui-wan-cu128 \
  --environment-id "azureml:comfyui-wan-cu128:$VERSION" \
  --code-path "azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --models-path "azureml://datastores/workspaceblobstore/paths/$MODELS_PREFIX/" \
  --compute "$AZUREML_COMPUTE" \
  --width 832 \
  --height 480 \
  --length 21 \
  --steps 20 \
  --filename-prefix aml-wan \
  --stream
```

Or submit with the YAML job definition:

```bash
az ml job create \
  --resource-group sc1-ml1 \
  --workspace-name sc1ml1 \
  --file azureml/job.yml \
  --set environment="azureml:comfyui-wan-cu128:$VERSION" \
  --set compute="azureml:$AZUREML_COMPUTE" \
  --set inputs.repo.path="azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --set inputs.models.path="azureml://datastores/workspaceblobstore/paths/$MODELS_PREFIX/" \
  --set inputs.width=832 \
  --set inputs.height=480 \
  --set inputs.length=21 \
  --set inputs.steps=20 \
  --set inputs.filename_prefix=aml-wan
```

Download outputs after the job finishes:

```bash
az ml job download \
  --resource-group sc1-ml1 \
  --workspace-name sc1ml1 \
  --name <job-name> \
  --download-path ./azureml-job-output
```

Run the lightweight local web UI for image upload + prompt submission:

```bash
python azureml/web_submit.py
```

The UI listens on `http://127.0.0.1:8080` by default, uploads the selected image into `workspaceblobstore`, then submits the existing `image_to_video_wan22_i2v_api.json` workflow against the current remote code/models snapshots recorded in `azureml/.current_version` and `azureml/.latest_env_version`. It uses `--compute` when passed, otherwise it reads `$AZUREML_COMPUTE`.

Useful overrides:

```bash
python azureml/web_submit.py \
  --port 8090 \
  --duration-seconds 5 \
  --code-version 20260518231130 \
  --environment-version 20260518145823
```
