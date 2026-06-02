from __future__ import annotations

import os


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    trimmed = value.strip()
    return trimmed or default


def normalize_compute_name(value: str | None) -> str | None:
    if value is None:
        return None
    trimmed = value.strip()
    if not trimmed:
        return None
    return trimmed.removeprefix("azureml:")


DEFAULT_SUBSCRIPTION_ID = _env("AZUREML_SUBSCRIPTION_ID", "6025ba02-1dfd-407f-b358-88f811c7c7aa")
DEFAULT_RESOURCE_GROUP = _env("AZUREML_RESOURCE_GROUP", "sc1-ml1")
DEFAULT_WORKSPACE_NAME = _env("AZUREML_WORKSPACE_NAME", "sc1ml1")
DEFAULT_COMPUTE = normalize_compute_name(_env("AZUREML_COMPUTE"))
DEFAULT_PROFILE = _env("AZUREML_PROFILE", "ltx")
DEFAULT_ENVIRONMENT_NAME = _env("AZUREML_ENVIRONMENT_NAME", "comfyui-wan-cu128")
DEFAULT_MODELS_NAME = _env("AZUREML_MODELS_NAME", "comfyui-wan-models")

COMPUTE_HELP = "AzureML compute target name. Defaults to $AZUREML_COMPUTE if set."
MISSING_COMPUTE_ERROR = "--compute is required unless AZUREML_COMPUTE is set."
