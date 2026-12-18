"""A new decision model starts outside the registry, with no network or credentials."""
import runpy

import pytest

from decisionlift import cli
from decisionlift.api import check_decision_model
from decisionlift.core.scaffold import init_model


@pytest.mark.parametrize("route", ["open_weight", "api"])
def test_scaffold_contract(tmp_path, route):
    folder = tmp_path / "my plugins"
    assert cli.main(["init-model", "demo_model", "--out", str(folder), "--access", route]) == 0
    file = folder / "demo_model.py"
    source = file.read_bytes()
    model = runpy.run_path(str(file))["MODEL"]
    assert model.name == "demo_model" and model.access == route
    with pytest.raises(ValueError, match="non-empty revision"):
        check_decision_model(model)
    with pytest.raises(FileExistsError):
        init_model("demo_model", route, folder)
    assert source == file.read_bytes()


@pytest.mark.parametrize("name", ["../x", "_hidden", "class", "aux", "name.py", "a/b", "0"])
def test_scaffold_rejects_bad_names(tmp_path, name):
    with pytest.raises(ValueError, match="identifier"):
        init_model(name, "api", tmp_path)
    assert not list(tmp_path.iterdir())


def test_scaffold_cannot_reuse_registry_name(tmp_path):
    with pytest.raises(SystemExit, match="registered"):
        cli.main(["init-model", "liquid", "--out", str(tmp_path), "--access", "api"])
    assert not list(tmp_path.iterdir())
