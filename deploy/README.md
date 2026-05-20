# Deploy `web_submit` To Azure Container Instances

This folder packages the `azureml/web_submit.py` portal as a small container and deploys it to Azure Container Instances (ACI).

## Files

- `web_submit.Dockerfile`: image for the portal
- `requirements-web-submit.txt`: minimal Python dependencies for the portal
- `entrypoint-web-submit.sh`: maps environment variables into `web_submit.py` CLI flags
- `build_web_submit_image.sh`: builds and pushes the image to Azure Container Registry (ACR)
- `deploy_web_submit_aci.sh`: deploys the image to ACI
- `web_submit_aci.env.example`: example configuration file

## Auth Model

The portal now uses `DefaultAzureCredential`, so it can run:

- locally with `az login`
- in ACI with a managed identity
- with service-principal environment variables if needed

For ACI, use a user-assigned managed identity and grant it the roles below.

## Required Azure Roles

On the managed identity used by the ACI container:

- `AcrPull` on the ACR that stores the image
- `AzureML Data Scientist` or a higher role on the AzureML workspace
- `Storage Blob Data Contributor` on the storage account or target container
- `Storage Blob Delegator` on the storage account

Why the storage roles are both needed:

- the portal uploads the input image and lists output blobs
- the portal generates user-delegation SAS URLs for gallery playback

## Configure

Copy the example config and fill in real values:

```bash
cp deploy/web_submit_aci.env.example deploy/web_submit_aci.env
```

The most important values are:

- `ACR_NAME`
- `ACI_RESOURCE_GROUP`
- `ACI_CONTAINER_NAME`
- `ACI_DNS_NAME_LABEL`
- `ACI_MANAGED_IDENTITY_RESOURCE_ID`
- `ACI_MANAGED_IDENTITY_CLIENT_ID`
- `WEB_SUBMIT_SUBSCRIPTION_ID`
- `WEB_SUBMIT_RESOURCE_GROUP`
- `WEB_SUBMIT_WORKSPACE_NAME`
- `WEB_SUBMIT_ENVIRONMENT_ID`
- `WEB_SUBMIT_CODE_VERSION`
- `WEB_SUBMIT_MODELS_VERSION`

If you already know the exact remote AML URIs, you can set:

- `WEB_SUBMIT_CODE_PATH`
- `WEB_SUBMIT_MODELS_PATH`

Those override the version-derived paths.

## Build And Push

```bash
bash deploy/build_web_submit_image.sh deploy/web_submit_aci.env
```

That runs `az acr build` and prints the pushed image reference.

## Deploy To ACI

```bash
bash deploy/deploy_web_submit_aci.sh deploy/web_submit_aci.env
```

The script creates a public container group and prints the resulting URL.

## Update Flow

When you publish a new AML code snapshot or environment version:

1. Update `WEB_SUBMIT_CODE_VERSION`, `WEB_SUBMIT_MODELS_VERSION`, and `WEB_SUBMIT_ENVIRONMENT_ID` in `deploy/web_submit_aci.env`.
2. Re-run `bash deploy/deploy_web_submit_aci.sh deploy/web_submit_aci.env`.

You only need to rebuild the container image when the portal code itself changes.

## Notes

- The container listens on `0.0.0.0:${PORT:-8080}`.
- No Azure CLI is required inside the container.
- The image only contains the AzureML portal code, not the full ComfyUI runtime.
