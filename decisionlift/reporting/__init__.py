"""Public charts, notebook output and the static leaderboard."""

from pathlib import Path

# Previously published study notebooks import their panels through this namespace.
# Only a source checkout has the paper's panels; they are outside the installed framework.
_checkout = Path(__file__).resolve().parents[2]
_panels = _checkout / "study" / "notebook_views"
if (_checkout / "config" / "structure.yaml").is_file() and _panels.is_dir():
    __path__.append(str(_panels))
