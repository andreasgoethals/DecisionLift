"""Include the canonical suite configuration in wheels without duplicating it in the source tree."""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithSuiteConfig(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "config"
        target = Path(self.build_lib) / "decisionlift" / "suites" / "_config"
        checkout_only = {"debug.yaml", "scheduling.yaml", "jev_prefix_pilot.yaml", "jev_smoke.yaml", "decision_pilot.yaml",
                         "paper_figures.yaml", "approved_additions.yaml"}
        public = {p.relative_to(source): p for p in source.rglob("*")
                  if p.is_file() and p.name not in checkout_only and not p.is_symlink() and p.suffix in {".yaml", ".csv"}
                  and ".local." not in p.name and not any(part.startswith(".") for part in p.relative_to(source).parts)}
        if target.is_symlink():
            raise ValueError("The generated suite configuration directory must be inside the build tree")
        for prior in target.rglob("*"):
            if (prior.is_file() or prior.is_symlink()) and prior.relative_to(target) not in public:
                prior.unlink()
        for relative, path in sorted(public.items()):
            destination = target / relative
            if destination.is_symlink():
                raise ValueError(f"Unexpected link at packaged configuration {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, destination)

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

setup(cmdclass={"build_py": BuildWithSuiteConfig})
