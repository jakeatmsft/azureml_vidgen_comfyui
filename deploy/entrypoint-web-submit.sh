#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_SUBMIT_SCRIPT="$ROOT_DIR/azureml/web_submit.py"

append_arg() {
  local env_name="$1"
  local flag="$2"
  local value="${!env_name:-}"
  if [[ -n "$value" ]]; then
    CMD+=("$flag" "$value")
  fi
}

PORT_VALUE="${PORT:-${WEB_SUBMIT_PORT:-8080}}"
HOST_VALUE="${WEB_SUBMIT_HOST:-0.0.0.0}"

CMD=(
  python
  "$WEB_SUBMIT_SCRIPT"
  --host "$HOST_VALUE"
  --port "$PORT_VALUE"
)

append_arg WEB_SUBMIT_SUBSCRIPTION_ID --subscription-id
append_arg WEB_SUBMIT_RESOURCE_GROUP --resource-group
append_arg WEB_SUBMIT_WORKSPACE_NAME --workspace-name
append_arg WEB_SUBMIT_COMPUTE --compute
append_arg WEB_SUBMIT_DEFAULT_PROFILE --default-profile
append_arg WEB_SUBMIT_GALLERY_PROFILE --gallery-profile
append_arg WEB_SUBMIT_ENVIRONMENT_ID --environment-id
append_arg WEB_SUBMIT_ENVIRONMENT_VERSION --environment-version
append_arg WEB_SUBMIT_WORKFLOW --workflow
append_arg WEB_SUBMIT_CODE_PATH --code-path
append_arg WEB_SUBMIT_CODE_VERSION --code-version
append_arg WEB_SUBMIT_MODELS_PATH --models-path
append_arg WEB_SUBMIT_MODELS_ASSET_KIND --models-asset-kind
append_arg WEB_SUBMIT_MODELS_VERSION --models-version
append_arg WEB_SUBMIT_REMOTE_ROOT --remote-root
append_arg WEB_SUBMIT_STORAGE_ACCOUNT --storage-account
append_arg WEB_SUBMIT_STORAGE_CONTAINER --storage-container
append_arg WEB_SUBMIT_UPLOAD_STORAGE_ACCOUNT --upload-storage-account
append_arg WEB_SUBMIT_UPLOAD_STORAGE_CONTAINER --upload-storage-container
append_arg WEB_SUBMIT_GALLERY_STORAGE_ACCOUNT --gallery-storage-account
append_arg WEB_SUBMIT_GALLERY_STORAGE_CONTAINER --gallery-storage-container
append_arg WEB_SUBMIT_GALLERY_OUTPUT_DATASTORE --gallery-output-datastore
append_arg WEB_SUBMIT_GALLERY_OUTPUT_PREFIX --gallery-output-prefix
append_arg WEB_SUBMIT_UPLOAD_PREFIX --upload-prefix
append_arg WEB_SUBMIT_WIDTH --width
append_arg WEB_SUBMIT_HEIGHT --height
append_arg WEB_SUBMIT_FPS --fps
append_arg WEB_SUBMIT_STEPS --steps
append_arg WEB_SUBMIT_CFG --cfg
append_arg WEB_SUBMIT_SAMPLER_NAME --sampler-name
append_arg WEB_SUBMIT_SCHEDULER --scheduler
append_arg WEB_SUBMIT_DENOISE --denoise
append_arg WEB_SUBMIT_BATCH_SIZE --batch-size
append_arg WEB_SUBMIT_FILENAME_PREFIX --filename-prefix
append_arg WEB_SUBMIT_DURATION_SECONDS --duration-seconds
append_arg WEB_SUBMIT_NEGATIVE_PROMPT --negative-prompt
append_arg WEB_SUBMIT_SAS_TTL_HOURS --sas-ttl-hours
append_arg WEB_SUBMIT_MAX_UPLOAD_MB --max-upload-mb
append_arg WEB_SUBMIT_WAN_ENVIRONMENT_ID --wan-environment-id
append_arg WEB_SUBMIT_WAN_ENVIRONMENT_VERSION --wan-environment-version
append_arg WEB_SUBMIT_WAN_MODELS_PATH --wan-models-path
append_arg WEB_SUBMIT_WAN_MODELS_ASSET_KIND --wan-models-asset-kind
append_arg WEB_SUBMIT_WAN_MODELS_VERSION --wan-models-version
append_arg WEB_SUBMIT_WAN_WORKFLOW --wan-workflow
append_arg WEB_SUBMIT_LTX_ENVIRONMENT_ID --ltx-environment-id
append_arg WEB_SUBMIT_LTX_ENVIRONMENT_VERSION --ltx-environment-version
append_arg WEB_SUBMIT_LTX_MODELS_PATH --ltx-models-path
append_arg WEB_SUBMIT_LTX_MODELS_ASSET_KIND --ltx-models-asset-kind
append_arg WEB_SUBMIT_LTX_MODELS_VERSION --ltx-models-version
append_arg WEB_SUBMIT_LTX_WORKFLOW --ltx-workflow
append_arg WEB_SUBMIT_LTX_I2V_ENVIRONMENT_ID --ltx_i2v-environment-id
append_arg WEB_SUBMIT_LTX_I2V_ENVIRONMENT_VERSION --ltx_i2v-environment-version
append_arg WEB_SUBMIT_LTX_I2V_MODELS_PATH --ltx_i2v-models-path
append_arg WEB_SUBMIT_LTX_I2V_MODELS_ASSET_KIND --ltx_i2v-models-asset-kind
append_arg WEB_SUBMIT_LTX_I2V_MODELS_VERSION --ltx_i2v-models-version
append_arg WEB_SUBMIT_LTX_I2V_WORKFLOW --ltx_i2v-workflow
append_arg WEB_SUBMIT_MINIMAX_H3_ENVIRONMENT_ID --minimax_h3-environment-id
append_arg WEB_SUBMIT_MINIMAX_H3_ENVIRONMENT_VERSION --minimax_h3-environment-version
append_arg WEB_SUBMIT_MINIMAX_H3_MODELS_PATH --minimax_h3-models-path
append_arg WEB_SUBMIT_MINIMAX_H3_MODELS_ASSET_KIND --minimax_h3-models-asset-kind
append_arg WEB_SUBMIT_MINIMAX_H3_MODELS_VERSION --minimax_h3-models-version
append_arg WEB_SUBMIT_MINIMAX_H3_WORKFLOW --minimax_h3-workflow

CMD+=("$@")

exec "${CMD[@]}"
