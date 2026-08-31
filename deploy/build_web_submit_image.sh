#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_FILE="$ROOT_DIR/deploy/web_submit_aci.env"
ENV_FILE="${1:-$DEFAULT_ENV_FILE}"
STAGING_DIR="$(mktemp -d)"

cleanup() {
  rm -rf "$STAGING_DIR"
}

trap cleanup EXIT

require_var() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    printf 'Missing required variable: %s\n' "$name" >&2
    exit 1
  fi
}

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

require_var ACR_NAME

IMAGE_NAME="${IMAGE_NAME:-web-submit-portal}"
IMAGE_TAG="${IMAGE_TAG:-$(date -u +%Y%m%d%H%M%S)}"

mkdir -p "$STAGING_DIR/azureml" "$STAGING_DIR/deploy"
# Exclude generated upload/job artifacts so the image build context does not recurse through nested repo copies.
tar \
  --exclude='.upload_code' \
  --exclude='.job_artifacts' \
  --exclude='__pycache__' \
  -C "$ROOT_DIR/azureml" \
  -cf - \
  . | tar -C "$STAGING_DIR/azureml" -xf -
cp -a "$ROOT_DIR/deploy/entrypoint-web-submit.sh" "$STAGING_DIR/deploy/"
cp -a "$ROOT_DIR/deploy/requirements-web-submit.txt" "$STAGING_DIR/deploy/"
cp -a "$ROOT_DIR/deploy/web_submit.Dockerfile" "$STAGING_DIR/deploy/"

az acr build \
  --registry "$ACR_NAME" \
  --image "$IMAGE_NAME:$IMAGE_TAG" \
  --file "$STAGING_DIR/deploy/web_submit.Dockerfile" \
  "$STAGING_DIR"

LOGIN_SERVER="$(az acr show --name "$ACR_NAME" --query loginServer -o tsv)"
printf '%s\n' "$LOGIN_SERVER/$IMAGE_NAME:$IMAGE_TAG"
