#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_FILE="$ROOT_DIR/deploy/web_submit_aci.env"
ENV_FILE="${1:-$DEFAULT_ENV_FILE}"

require_var() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    printf 'Missing required variable: %s\n' "$name" >&2
    exit 1
  fi
}

append_env_var() {
  local name="$1"
  local value="${!name:-}"
  if [[ -n "$value" ]]; then
    ENV_VARS+=("${name}=${value}")
  fi
}

if [[ ! -f "$ENV_FILE" ]]; then
  printf 'Config file not found: %s\n' "$ENV_FILE" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

require_var ACI_RESOURCE_GROUP
require_var ACI_CONTAINER_NAME
require_var ACI_DNS_NAME_LABEL
require_var ACI_MANAGED_IDENTITY_RESOURCE_ID
require_var ACI_MANAGED_IDENTITY_CLIENT_ID

IMAGE_NAME="${IMAGE_NAME:-web-submit-portal}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
ACI_PORT="${ACI_PORT:-8080}"
ACI_CPU="${ACI_CPU:-1}"
ACI_MEMORY="${ACI_MEMORY:-2}"
ACI_ACR_IDENTITY_RESOURCE_ID="${ACI_ACR_IDENTITY_RESOURCE_ID:-$ACI_MANAGED_IDENTITY_RESOURCE_ID}"

if [[ -n "${ACI_IMAGE:-}" ]]; then
  FULL_IMAGE="$ACI_IMAGE"
else
  require_var ACR_NAME
  LOGIN_SERVER="$(az acr show --name "$ACR_NAME" --query loginServer -o tsv)"
  FULL_IMAGE="$LOGIN_SERVER/$IMAGE_NAME:$IMAGE_TAG"
fi

ACI_REGISTRY_LOGIN_SERVER="${ACI_REGISTRY_LOGIN_SERVER:-${FULL_IMAGE%%/*}}"

ENV_VARS=(
  "PORT=${ACI_PORT}"
  "AZURE_CLIENT_ID=${ACI_MANAGED_IDENTITY_CLIENT_ID}"
)

append_env_var WEB_SUBMIT_HOST
append_env_var WEB_SUBMIT_SUBSCRIPTION_ID
append_env_var WEB_SUBMIT_RESOURCE_GROUP
append_env_var WEB_SUBMIT_WORKSPACE_NAME
append_env_var WEB_SUBMIT_COMPUTE
append_env_var WEB_SUBMIT_DEFAULT_PROFILE
append_env_var WEB_SUBMIT_GALLERY_PROFILE
append_env_var WEB_SUBMIT_ENVIRONMENT_ID
append_env_var WEB_SUBMIT_ENVIRONMENT_VERSION
append_env_var WEB_SUBMIT_WORKFLOW
append_env_var WEB_SUBMIT_CODE_PATH
append_env_var WEB_SUBMIT_CODE_VERSION
append_env_var WEB_SUBMIT_MODELS_PATH
append_env_var WEB_SUBMIT_MODELS_ASSET_KIND
append_env_var WEB_SUBMIT_MODELS_VERSION
append_env_var WEB_SUBMIT_REMOTE_ROOT
append_env_var WEB_SUBMIT_STORAGE_ACCOUNT
append_env_var WEB_SUBMIT_STORAGE_CONTAINER
append_env_var WEB_SUBMIT_UPLOAD_STORAGE_ACCOUNT
append_env_var WEB_SUBMIT_UPLOAD_STORAGE_CONTAINER
append_env_var WEB_SUBMIT_GALLERY_STORAGE_ACCOUNT
append_env_var WEB_SUBMIT_GALLERY_STORAGE_CONTAINER
append_env_var WEB_SUBMIT_GALLERY_OUTPUT_DATASTORE
append_env_var WEB_SUBMIT_GALLERY_OUTPUT_PREFIX
append_env_var WEB_SUBMIT_UPLOAD_PREFIX
append_env_var WEB_SUBMIT_WIDTH
append_env_var WEB_SUBMIT_HEIGHT
append_env_var WEB_SUBMIT_FPS
append_env_var WEB_SUBMIT_STEPS
append_env_var WEB_SUBMIT_CFG
append_env_var WEB_SUBMIT_SAMPLER_NAME
append_env_var WEB_SUBMIT_SCHEDULER
append_env_var WEB_SUBMIT_DENOISE
append_env_var WEB_SUBMIT_BATCH_SIZE
append_env_var WEB_SUBMIT_FILENAME_PREFIX
append_env_var WEB_SUBMIT_DURATION_SECONDS
append_env_var WEB_SUBMIT_NEGATIVE_PROMPT
append_env_var WEB_SUBMIT_SAS_TTL_HOURS
append_env_var WEB_SUBMIT_MAX_UPLOAD_MB
append_env_var WEB_SUBMIT_WAN_ENVIRONMENT_ID
append_env_var WEB_SUBMIT_WAN_ENVIRONMENT_VERSION
append_env_var WEB_SUBMIT_WAN_MODELS_PATH
append_env_var WEB_SUBMIT_WAN_MODELS_ASSET_KIND
append_env_var WEB_SUBMIT_WAN_MODELS_VERSION
append_env_var WEB_SUBMIT_WAN_WORKFLOW
append_env_var WEB_SUBMIT_LTX_ENVIRONMENT_ID
append_env_var WEB_SUBMIT_LTX_ENVIRONMENT_VERSION
append_env_var WEB_SUBMIT_LTX_MODELS_PATH
append_env_var WEB_SUBMIT_LTX_MODELS_ASSET_KIND
append_env_var WEB_SUBMIT_LTX_MODELS_VERSION
append_env_var WEB_SUBMIT_LTX_WORKFLOW
append_env_var WEB_SUBMIT_LTX_I2V_ENVIRONMENT_ID
append_env_var WEB_SUBMIT_LTX_I2V_ENVIRONMENT_VERSION
append_env_var WEB_SUBMIT_LTX_I2V_MODELS_PATH
append_env_var WEB_SUBMIT_LTX_I2V_MODELS_ASSET_KIND
append_env_var WEB_SUBMIT_LTX_I2V_MODELS_VERSION
append_env_var WEB_SUBMIT_LTX_I2V_WORKFLOW
append_env_var WEB_SUBMIT_MINIMAX_H3_ENVIRONMENT_ID
append_env_var WEB_SUBMIT_MINIMAX_H3_ENVIRONMENT_VERSION
append_env_var WEB_SUBMIT_MINIMAX_H3_MODELS_PATH
append_env_var WEB_SUBMIT_MINIMAX_H3_MODELS_ASSET_KIND
append_env_var WEB_SUBMIT_MINIMAX_H3_MODELS_VERSION
append_env_var WEB_SUBMIT_MINIMAX_H3_WORKFLOW

if [[ -z "${WEB_SUBMIT_HOST:-}" ]]; then
  ENV_VARS+=("WEB_SUBMIT_HOST=0.0.0.0")
fi

CMD=(
  az container create
  --resource-group "$ACI_RESOURCE_GROUP"
  --name "$ACI_CONTAINER_NAME"
  --image "$FULL_IMAGE"
  --os-type Linux
  --restart-policy Always
  --cpu "$ACI_CPU"
  --memory "$ACI_MEMORY"
  --ports "$ACI_PORT"
  --ip-address Public
  --dns-name-label "$ACI_DNS_NAME_LABEL"
  --assign-identity "$ACI_MANAGED_IDENTITY_RESOURCE_ID"
  --environment-variables "${ENV_VARS[@]}"
)

if [[ -n "${ACI_LOCATION:-}" ]]; then
  CMD+=(--location "$ACI_LOCATION")
fi

if [[ -n "${ACI_ACR_IDENTITY_RESOURCE_ID:-}" ]]; then
  CMD+=(
    --registry-login-server "$ACI_REGISTRY_LOGIN_SERVER"
    --acr-identity "$ACI_ACR_IDENTITY_RESOURCE_ID"
  )
fi

"${CMD[@]}"

FQDN="$(az container show \
  --resource-group "$ACI_RESOURCE_GROUP" \
  --name "$ACI_CONTAINER_NAME" \
  --query ipAddress.fqdn \
  -o tsv)"

printf 'Deployed: http://%s:%s/\n' "$FQDN" "$ACI_PORT"
