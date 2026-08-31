# Deploy `web_submit` To Azure Container Instances

This folder packages `azureml/web_submit.py` as a small container and deploys it to Azure Container Instances (ACI).

## Files

- `web_submit.Dockerfile`: image for the portal
- `requirements-web-submit.txt`: minimal Python dependencies for the portal
- `entrypoint-web-submit.sh`: maps environment variables into `web_submit.py` CLI flags
- `build_web_submit_image.sh`: builds and pushes the image to Azure Container Registry (ACR)
- `deploy_web_submit_aci.sh`: deploys the image to ACI
- `web_submit_aci.env.example`: example configuration file

## Auth Model

The portal uses `DefaultAzureCredential`, so it can run:

- locally with `az login`
- in ACI with a managed identity
- with service-principal environment variables if needed

For ACI, use a user-assigned managed identity and grant it:

- `AcrPull` on the ACR that stores the image
- `AzureML Data Scientist` or higher on the workspace
- `Storage Blob Data Contributor` on the storage account or container
- `Storage Blob Delegator` on the storage account

The storage roles are required because the portal uploads input images, lists output blobs, and generates user-delegation SAS URLs for the gallery.

## Configure

Copy the example config and fill in real values:

```bash
cp deploy/web_submit_aci.env.example deploy/web_submit_aci.env
```

The most important portal settings are:

- `WEB_SUBMIT_DEFAULT_PROFILE`
- `WEB_SUBMIT_GALLERY_PROFILE`
- `WEB_SUBMIT_CODE_VERSION`
- `WEB_SUBMIT_LTX_ENVIRONMENT_ID`
- `WEB_SUBMIT_LTX_MODELS_VERSION`
- `WEB_SUBMIT_LTX_I2V_ENVIRONMENT_ID`
- `WEB_SUBMIT_LTX_I2V_MODELS_VERSION`
- `WEB_SUBMIT_WAN_ENVIRONMENT_ID`
- `WEB_SUBMIT_WAN_MODELS_VERSION`
- `WEB_SUBMIT_MINIMAX_H3_ENVIRONMENT_ID`
- `WEB_SUBMIT_MINIMAX_H3_MODELS_VERSION`

If you already know the exact remote AML URIs, you can set:

- `WEB_SUBMIT_CODE_PATH`
- `WEB_SUBMIT_LTX_MODELS_PATH`
- `WEB_SUBMIT_LTX_I2V_MODELS_PATH`
- `WEB_SUBMIT_WAN_MODELS_PATH`
- `WEB_SUBMIT_MINIMAX_H3_MODELS_PATH`

Those override the version-derived datastore paths.

Generic knobs like `WEB_SUBMIT_DURATION_SECONDS`, `WEB_SUBMIT_WIDTH`, and `WEB_SUBMIT_STEPS` only apply to the selected `WEB_SUBMIT_DEFAULT_PROFILE`.

## Build And Push

```bash
bash deploy/build_web_submit_image.sh deploy/web_submit_aci.env
```

## Deploy To ACI

```bash
bash deploy/deploy_web_submit_aci.sh deploy/web_submit_aci.env
```

The script creates a public container group and prints the resulting URL.

## Update Flow

When you publish a new code snapshot or profile-specific AML asset:

1. Update `WEB_SUBMIT_CODE_VERSION`.
2. Update the WAN, MiniMax H3, LTX first/last-frame, or LTX image-to-video environment/model version variables that changed.
3. Re-run `bash deploy/deploy_web_submit_aci.sh deploy/web_submit_aci.env`.

You only need to rebuild the container image when the portal code itself changes.

## Notes

- The container listens on `0.0.0.0:${PORT:-8080}`.
- The hosted portal exposes four model options from the UI: WAN, MiniMax H3, LTX image-to-video, and LTX first/last frame.
- The image contains the portal only, not the full ComfyUI runtime.
