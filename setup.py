"""Build the framework wheel: packaged suites, schemas and plug-in defaults, never the study.

`config/` is the paper's study configuration and stays in the checkout. An installed framework
runs from its own package data (suite YAMLs, score schema, plug-in defaults); in a study
checkout it reads that checkout's `config/` (see `decisionlift.core.utils.structure.INSTALLED`).
The build only adds inert reference copies that the framework verifies by checksum.
"""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithReferenceSources(build_py):
    def run(self):
        super().run()
        root = Path(__file__).parent
        package = Path(self.build_lib) / "decisionlift"
        # Store reference scripts as inert data, including their upstream revision directory.
        references = root / "decisionlift" / "datasets" / "upstream"
        for path in references.glob("*/*.py"):
            destination = package / "datasets" / "upstream" / path.relative_to(references)
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, destination)
        for name in ("tokenization.py", "decision_tokenization.py"):
            destination = package / "_frozen" / "src" / "jev" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(root / "src" / "jev" / name, destination)
        runner = package / "platform" / "vsc" / "_scripts" / "framework_cell.slurm"
        runner.parent.mkdir(parents=True, exist_ok=True)
        copy2(root / "scripts" / "slurm" / runner.name, runner)


setup(cmdclass={"build_py": BuildWithReferenceSources})
