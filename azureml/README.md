# AzureML Job Submission

This workspace blocks AzureML's default local staging flow with `KeyBasedAuthenticationNotPermitted`. The supported path is:

1. Upload code and any reusable model bundles to `workspaceblobstore` with `--auth-mode login`.
2. Submit jobs that mount those remote URIs directly.
3. Let the job write outputs back to the default AzureML job output location.

## How The Submitters Work

- `azureml/register_and_submit.py` is the direct CLI. It resolves the workflow profile, environment, models input, and AzureML command job definition.
- `azureml/web_submit.py` is a thin UI wrapper over the same backend. If you upload a reference image, it stores the blob under `$REMOTE_ROOT/web-inputs/...`, creates a user-delegation SAS URL, and passes that URL into `register_and_submit.py`.
- When `--code-path` is set, the job mounts the uploaded repo snapshot and runs from that mounted folder instead of letting AzureML package local code.
- When `--models-path` is omitted, the submit script inspects the selected workflow, copies only the referenced model files plus `src/models/configs/*.yaml`, registers that bundle as a `uri_folder` data asset, and mounts it as the job's `models` input.
- If you already have a registered models asset for the requested version, `--skip-data-upload` reuses `azureml:<models-name>:<version>` instead of uploading it again.

## Prerequisites

Authenticate first:

```bash
az login
az account set --subscription 6025ba02-1dfd-407f-b358-88f811c7c7aa
```

The Python helpers use `DefaultAzureCredential`. Local development typically works through `az login`; hosted deployments can also use managed identity via `AZURE_CLIENT_ID`.

## Defaults

```bash
export AZUREML_COMPUTE=<your-azureml-compute-name>
export ACCOUNT=sc1mlworkspace1687429816
export CONTAINER=azureml-blobstore-a2f597f4-1a31-4e25-9c39-aa7e2d3b6df0
export REMOTE_ROOT=codex/comfyui
export VERSION=$(date -u +%Y%m%d%H%M%S)

export CODE_PREFIX=$REMOTE_ROOT/code/$VERSION
export WAN_MODELS_PREFIX=$REMOTE_ROOT/models/wan/$VERSION
export LTX_MODELS_PREFIX=$REMOTE_ROOT/models/ltx/$VERSION
```

## Register Environments

If you already have environment IDs such as `azureml:comfyui-ltx-cu128:<version>`, reuse them with `--environment-id` and skip this step.

The WAN and LTX profiles use separate AzureML environment names even if you register them from the same base image:

```bash
az acr build \
  --registry sc1mlcr \
  --image comfyui-runtime:$VERSION \
  --file azureml/context/Dockerfile \
  azureml/context

python - <<'PY'
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment
from azure.identity import AzureCliCredential
import os

client = MLClient(
    AzureCliCredential(),
    "6025ba02-1dfd-407f-b358-88f811c7c7aa",
    "sc1-ml1",
    "sc1ml1",
)
version = os.environ["VERSION"]
image = f"sc1mlcr.azurecr.io/comfyui-runtime:{version}"

for env_name in ("comfyui-wan-cu128", "comfyui-ltx-cu128"):
    env = Environment(
        name=env_name,
        version=version,
        image=image,
        description=f"ComfyUI runtime for {env_name}.",
    )
    created = client.environments.create_or_update(env)
    print(created.id)
PY
```

`register_and_submit.py` can also register an environment for the current version when you omit `--environment-id`. Use `--environment-image` to register from a prebuilt image, or omit it to build from `azureml/context/`.

## Upload Code

Upload a repo snapshot once per version and reference it through `--code-path`:

```bash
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
```

The resulting code URI is:

- `azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/`

## Choose A Models Input Strategy

### Reuse Remote Model Roots

Keep WAN and LTX assets under different datastore roots so AzureML only mounts the family required by the selected profile:

- WAN: `azureml://datastores/workspaceblobstore/paths/$WAN_MODELS_PREFIX/`
- LTX: `azureml://datastores/workspaceblobstore/paths/$LTX_MODELS_PREFIX/`

Each remote root should look like a ComfyUI `models/` folder, for example `diffusion_models/...`, `vae/...`, `checkpoints/...`, `text_encoders/...`, and any needed `configs/*.yaml`.

Example upload for a prepared profile-specific models folder:

```bash
az storage blob upload-batch \
  --account-name "$ACCOUNT" \
  --auth-mode login \
  --destination "$CONTAINER" \
  --destination-path "$WAN_MODELS_PREFIX" \
  --source /path/to/prepared-models/wan \
  --overwrite true
```

### Auto-Stage A Minimal Models Asset

If you omit `--models-path`, `register_and_submit.py` reads the selected workflow JSON, finds the referenced model filenames, copies only those files from local `src/models/`, includes `src/models/configs/*.yaml`, registers the bundle as a `uri_folder` data asset, and mounts that asset into the job.

This is the simplest option when you are submitting from a machine that already has the needed local models.

## Submit Jobs From The CLI

LTX 2.3 using uploaded code plus a remote LTX models root:

```bash
python azureml/register_and_submit.py \
  --profile ltx \
  --version "$VERSION" \
  --environment-id "azureml:comfyui-ltx-cu128:$VERSION" \
  --code-path "azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --models-path "azureml://datastores/workspaceblobstore/paths/$LTX_MODELS_PREFIX/" \
  --compute "$AZUREML_COMPUTE" \
  --stream
```

WAN 2.2 image-to-video using uploaded code, a remote WAN models root, and a signed input image URL:

```bash
python azureml/register_and_submit.py \
  --profile wan \
  --version "$VERSION" \
  --environment-id "azureml:comfyui-wan-cu128:$VERSION" \
  --code-path "azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --models-path "azureml://datastores/workspaceblobstore/paths/$WAN_MODELS_PREFIX/" \
  --compute "$AZUREML_COMPUTE" \
  --input-image-url "<signed-image-url>" \
  --input-image-filename input.png \
  --stream
```

LTX 2.3 using uploaded code and an auto-staged minimal models asset from local `src/models/`:

```bash
python azureml/register_and_submit.py \
  --profile ltx \
  --version "$VERSION" \
  --environment-id "azureml:comfyui-ltx-cu128:$VERSION" \
  --code-path "azureml://datastores/workspaceblobstore/paths/$CODE_PREFIX/" \
  --compute "$AZUREML_COMPUTE" \
  --stream
```

## Local Submit Portal

Run the lightweight upload-and-submit UI:

```bash
python azureml/web_submit.py --default-profile ltx --gallery-profile ltx
```

The portal:

- lets you switch between the WAN and LTX profiles from the UI
- allows LTX text-to-video runs with no reference image
- uploads reference images to blob storage and passes a SAS URL into the shared submit backend
- reads `azureml/.current_version` for the default code version
- reads `azureml/.latest_env_version` for the shared default environment version
- keeps the gallery focused on completed LTX jobs by default

Useful overrides:

```bash
python azureml/web_submit.py \
  --default-profile wan \
  --gallery-profile ltx \
  --wan-environment-id "azureml:comfyui-wan-cu128:20260518145823" \
  --wan-models-version 20260518231130 \
  --ltx-environment-id "azureml:comfyui-ltx-cu128:20260521093556" \
  --ltx-models-version 20260521093556
```

## Outputs

AzureML writes the `generated` output to `workspaceblobstore/azureml/<job-name>/generated/`. The portal gallery reads from that same location.

Download job artifacts after completion:

```bash
az ml job download \
  --resource-group sc1-ml1 \
  --workspace-name sc1ml1 \
  --name <job-name> \
  --download-path ./azureml-job-output
```
