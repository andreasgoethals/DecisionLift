"""API-key resolution for hosted decision models. The key value is never logged or recorded.

Resolution order (the first source that is PRESENT wins; an invalid value there is an error,
never a silent fall-through to another key):

1. an explicit `api_key=` argument (for example a hidden prompt in a guarded CLI);
2. the model's provider-specific variable (`CredentialSpec.env_var`, e.g. `TYPESAFE_API_KEY`
   for Jev, which keeps precedence as AGENTS.md requires);
3. the standard variable `DECISIONLIFT_<PROVIDER>_API_KEY`;
4. the user secrets file named by `DECISIONLIFT_SECRETS_FILE` or, off-cluster,
   `~/.config/decisionlift/credentials.json`: an untracked JSON object
   `{"<provider>": {"api_key": "..."}}` (or `{"<provider>": "..."}`);
5. the model's own ignored local file (`CredentialSpec.local_file`, e.g.
   `secrets/typesafe.local.json` = `{"api_key": "..."}`), read only off-cluster and never
   transferred to VSC;
6. otherwise `CredentialMissingError`, which names every option above.

Keys never enter request settings, cache keys, provenance, manifests or exception messages,
so they are never part of an identity. `redact` removes a key from any text before display.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from decisionlift.core.interfaces import CredentialSpec
from decisionlift.core.utils import paths

SECRETS_FILE_ENV = "DECISIONLIFT_SECRETS_FILE"
REDACTED = "<redacted>"
DEFAULT_FILE = Path.home() / ".config" / "decisionlift" / "credentials.json"


def init_file(providers) -> Path:
    """Create an empty, user-local template once. Never open an existing file for writing."""
    if paths.on_cluster():
        raise CredentialFormatError("Configure a cluster secret through the environment.")
    if SECRETS_FILE_ENV in os.environ:
        raise CredentialFormatError("Unset DECISIONLIFT_SECRETS_FILE to initialize the default file.")
    DEFAULT_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    template = {"_help": "Replace the empty api_key for each provider you use. Never commit or share this file.",
                **{name: {"api_key": None} for name in sorted(set(providers))}}
    with open(DEFAULT_FILE, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as handle:
        json.dump(template, handle, indent=2)
        handle.write("\n")
    return DEFAULT_FILE


class CredentialFormatError(ValueError):
    """A local configuration/paste problem, detected before authentication or inference."""


class CredentialMissingError(CredentialFormatError):
    """No source supplied a key; the message lists every supported source."""


def standard_env(provider: str) -> str:
    """`DECISIONLIFT_<PROVIDER>_API_KEY`, with non-alphanumerics mapped to underscores."""
    return "DECISIONLIFT_" + re.sub(r"[^A-Z0-9]", "_", provider.upper()) + "_API_KEY"


def _local_path(spec: CredentialSpec, local_path) -> Path | None:
    if local_path is not None:
        return Path(local_path)
    if spec.local_file:
        path = Path(spec.local_file)
        return path if path.is_absolute() else paths.REPO_ROOT / path
    return None


def _secrets_entry(spec: CredentialSpec):
    location = os.environ.get(SECRETS_FILE_ENV)
    if location is None:
        if paths.on_cluster() or not DEFAULT_FILE.is_file():
            return None, False
        path = DEFAULT_FILE
    else:
        path = Path(location).expanduser()
    label = SECRETS_FILE_ENV if location is not None else "default credentials"
    if not path.is_file():
        raise CredentialFormatError(f"{label} does not name an existing file.")
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise CredentialFormatError(f"The {label} file must be a JSON object.") from None
    if not isinstance(document, dict):
        raise CredentialFormatError(f"The {label} file must be a JSON object.")
    if spec.provider not in document:
        return None, False
    entry = document[spec.provider]
    if isinstance(entry, dict):
        if "api_key" not in entry:
            raise CredentialFormatError(f"The {label} entry needs an api_key string.")
        entry = entry["api_key"]
    if location is None and entry is None:
        return None, False  # An unused template entry.
    return entry, True


def _local_file_value(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))["api_key"]
    except (OSError, ValueError, KeyError, TypeError):
        raise CredentialFormatError(
            "The local credential file must be a JSON object with an api_key string."
        ) from None


def source(spec: CredentialSpec, *, api_key: str | None = None, local_path=None) -> str | None:
    """The NAME of the source that would supply the key (never its value), or None."""
    if api_key is not None:
        return "argument"
    for name in filter(None, (spec.env_var, standard_env(spec.provider))):
        if name in os.environ:
            return name
    if _secrets_entry(spec)[1]:
        return SECRETS_FILE_ENV if SECRETS_FILE_ENV in os.environ else str(DEFAULT_FILE)
    path = _local_path(spec, local_path)
    if path is not None and not paths.on_cluster() and path.is_file():
        return str(path)
    return None


def present(spec: CredentialSpec, *, local_path=None) -> bool:
    """Presence only: no file content is validated and no value is returned."""
    if any(name in os.environ for name in filter(None, (spec.env_var, standard_env(spec.provider)))):
        return True
    try:
        if _secrets_entry(spec)[1]:
            return True
    except CredentialFormatError:
        return True  # Configured but malformed: resolution reports the problem.
    path = _local_path(spec, local_path)
    return path is not None and not paths.on_cluster() and path.is_file()


def options(spec: CredentialSpec) -> str:
    """Human-readable list of every supported source (no values)."""
    found = [name for name in (spec.env_var, standard_env(spec.provider)) if name]
    text = "set " + " or ".join(found)
    text += f", add a {spec.provider!r} entry in ~/.config/decisionlift/credentials.json or the file named by {SECRETS_FILE_ENV}"
    if spec.local_file:
        text += f", or create the ignored local file {spec.local_file} (off-cluster only)"
    return text


def resolve_api_key(spec: CredentialSpec, *, api_key: str | None = None, local_path=None) -> str:
    """The validated key from the first present source (see the module docstring)."""
    value, found = api_key, api_key is not None
    if not found:
        for name in filter(None, (spec.env_var, standard_env(spec.provider))):
            if name in os.environ:
                value, found = os.environ[name], True
                break
    if not found:
        value, found = _secrets_entry(spec)
    if not found:
        path = _local_path(spec, local_path)
        if path is not None and not paths.on_cluster() and path.is_file():
            value, found = _local_file_value(path), True
    if not found:
        raise CredentialMissingError(
            f"No API key is configured for {spec.provider} (empty). To provide one, {options(spec)}."
        )
    return validate_key(value)


def validate_key(value) -> str:
    if not isinstance(value, str):
        raise CredentialFormatError("The configured API key must be a string.")
    value = value.strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise CredentialFormatError(
            "The API key is empty or contains whitespace/control/non-ASCII characters. "
            "Copy only the key value. In classic PowerShell, use right-click or Shift+Insert "
            "to paste into a hidden prompt, or use Read-Host -AsSecureString."
        )
    return value


def redact(text: str, *secrets: str) -> str:
    """Replace every occurrence of each nonempty secret in `text`."""
    forms = {s for s in secrets if s}
    forms.update(json.dumps(s, ensure_ascii=ascii_only)[1:-1]
                 for s in secrets if s for ascii_only in (True, False))
    for value in sorted(forms, key=len, reverse=True):
        text = text.replace(value, REDACTED)
    return text


def bearer_headers(key: str) -> dict:
    """Request headers for a bearer-token API; keep them out of logs and records."""
    return {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
