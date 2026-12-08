"""Jev credentials through the standard resolution of
`decisionlift.models.decision.hosted.key_resolution`; never emit their value.

`TYPESAFE_API_KEY` keeps precedence, then `DECISIONLIFT_JEV_API_KEY`, the
`DECISIONLIFT_SECRETS_FILE` entry and finally the owner's ignored local file (off-cluster).
"""

from decisionlift.core.interfaces import CredentialSpec
from decisionlift.core.utils import paths
from decisionlift.models.decision.hosted import key_resolution as _credentials
from decisionlift.models.decision.hosted.key_resolution import (  # noqa: F401 (public names)
    CredentialFormatError,
    CredentialMissingError,
)

LOCAL_CREDENTIAL_PATH = paths.REPO_ROOT / "secrets/typesafe.local.json"
JEV_CREDENTIALS = CredentialSpec(provider="jev", env_var="TYPESAFE_API_KEY",
                                 local_file="secrets/typesafe.local.json")


def credentials_available():
    return _credentials.present(JEV_CREDENTIALS, local_path=LOCAL_CREDENTIAL_PATH)


def credential_present(env_var, local_path, provider=None):
    """Presence only: the ignored file is checked for existence, never read."""
    spec = CredentialSpec(provider=provider or env_var.removesuffix("_API_KEY").lower(), env_var=env_var)
    return _credentials.present(spec, local_path=local_path)


def api_key():
    return _credentials.resolve_api_key(JEV_CREDENTIALS, local_path=LOCAL_CREDENTIAL_PATH)


def read_api_key(env_var, local_path, provider=None):
    """Provider-neutral loader with the standard resolution order (never the file on VSC)."""
    spec = CredentialSpec(provider=provider or env_var.removesuffix("_API_KEY").lower(), env_var=env_var)
    return _credentials.resolve_api_key(spec, local_path=local_path)


def error_hint(exc):
    # Do not print arbitrary SDK exception messages: they may contain request details.
    if isinstance(exc, CredentialFormatError):
        return "API key input rejected locally; check secrets/typesafe.local.json or paste only the key using right-click or Shift+Insert. No request was sent."
    if getattr(exc, "status", None) == 401:
        return "TypeSafe rejected the configured key. Check secrets/typesafe.local.json or the TYPESAFE_API_KEY environment override; use --check-account before inference."
    return None
