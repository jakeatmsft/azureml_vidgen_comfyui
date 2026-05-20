from __future__ import annotations

import os

from azure.identity import DefaultAzureCredential


def build_credential() -> DefaultAzureCredential:
    managed_identity_client_id = os.getenv("AZURE_CLIENT_ID") or None
    return DefaultAzureCredential(
        exclude_interactive_browser_credential=True,
        managed_identity_client_id=managed_identity_client_id,
    )
