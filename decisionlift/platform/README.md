# Platform adapters

The framework runs on any hardware through one interface, [`decisionlift.core.platform`](../core/platform.py). Framework code calls its functions, such as `executor()`, `configured_root()`, `validate_accelerator()` and `job_context()`. Each call goes to the adapter selected when the call is made. Framework code never imports an adapter.

The optional `allocation_limits()` hook returns `AllocationLimits`. Its `gpu_family` and ordered `time_buckets_hours` govern device checks and job sizing. The reference profile still requires B200 measurements and a maximum job length of 72 hours. A profile from different hardware belongs to a separate study.

## Selecting an adapter

`DECISIONLIFT_PLATFORM` names the adapter in one of three ways:

| Value | Adapter |
|---|---|
| `local` | [`local.py`](local.py): one machine, outputs under the working directory (or `DECISIONLIFT_DURABLE_ROOT`), commands run as subprocesses |
| `slurm` | [`slurm.py`](slurm.py): any Slurm cluster with a shared file system. Storage behaves as with `local`, and each cell is submitted with `sbatch --wrap`. `DECISIONLIFT_SLURM_ACCOUNT`, `_PARTITION` and `_CLUSTERS` set site defaults |
| `vsc` | [Paper deployment](../../deployments/adapters/vsc) in the source checkout |
| another name | an entry point of that name in the `decisionlift.platforms` group, else an importable module path |

An installed wheel defaults to `local`. The study checkout can detect VSC automatically. Its optional adapter search path is relative to the source package and never taken from the working directory of an installed wheel. `decisionlift run --component X` shows each missing cell with the submission the selected adapter would make. `--submit` hands the cells to that adapter's executor.

## Checking an implementation

Run `decisionlift check-platform local`, then repeat with the name of the new adapter. The checker validates required hooks and any optional hook the adapter exposes against the positional calls made by the framework. A missing optional hook uses the framework default. An incompatible signature fails before dispatch. The check cannot establish filesystem permissions, queue access, accelerator availability or runtime compatibility. Verify those with a small allocation at the target site.

## The interface

An adapter is a module, or any object, that provides every name in `core.platform.HOOKS` with the signature of the `Platform` protocol:

- **Storage:** `on_cluster`, `data_root`, `scratch_root`, `configured_root`, `supports_publication_root`, `storage_policy_failures`, `staging_environment`.
- **Policy:** `check_if_present` (frozen execution sources), `validate_accelerator`, `require_cpu_staging`, `cpu_cluster`, `require_export_allocation`.
- **Identity:** `active_identity` (container), `current_identity`, `control_runtime_marker`, `job_origin`, `redact_paths`.
- **Execution:** `executor(kind)` returns a `core.interfaces.Executor` with `submit(command, resources=, dependencies=)`. Batch executors also implement `BatchCellExecutor` (`cell_job`, `command`) so that suite cells can be planned and displayed.

`OPTIONAL_HOOKS` covers shared representation inputs, job identity and partition, CPU and memory limits, temporary storage, local predictor paths, publisher arguments and encoder training. An adapter must explicitly authorize supervised encoder training. Without that hook the operation stops before fitting. The local adapter respects scheduler resource limits inherited by a subprocess. A new platform can supply its own `AllocationLimits` for job sizing.

The reference study retains the original gate launchers and the execution rules under which it measured each result. A reviewer on another machine applies those same checks to the saved evidence. Changing the selected executor cannot qualify an old receipt under a different policy. The portable package supplies the interfaces and readers. Reproducing the entire study also needs its configuration, evidence and a qualified execution environment.

## Adding a cluster

1. Start from `slurm.py` if the site needs only batch submission. Otherwise start from `local.py` and replace the storage and policy hooks the site requires.
2. Subclass `slurm.SlurmExecutor` to add site defaults or a wrapper script (override `cell_job`), or write an executor for another scheduler.
3. Register it from your own package:

   ```toml
   [project.entry-points."decisionlift.platforms"]
   mysite = "mysite_decisionlift.platform"
   ```

   Then set `DECISIONLIFT_PLATFORM=mysite`.
4. Run `decisionlift check-platform mysite`. This checks required call signatures without executing the hooks. Then preview a real cell and test storage, job submission and recovery on the target system.

A platform can be a module or an object implementing `decisionlift.api.Platform`. Register an instance when using a class. A site with ordinary shared storage can delegate to the generic Slurm adapter and override only its executor. Model plug-ins and site adapters register independently.

## Worked example: VSC

[The study adapter](../../deployments/adapters/vsc/__init__.py) implements the KU Leuven deployment. Its files live outside the installable package. The checkout retains the `decisionlift.platform.vsc` import name for recorded jobs and scripts. [Reference metadata](../suites/reference.json) lets a reader validate historical receipts without importing the deployment.

- Durable storage is GPFS PROJECT (`storage_config`), with DATA and native scratch beside it (`scratch_stage`).
- `check_if_present` refuses to run unless the job uses its frozen execution-source worktree (`freeze`).
- `validate_accelerator` rejects A100 allocations (`scheduling`).
- `active_identity` returns the sealed container (`containers`).
- `executor("batch")` returns [`cell_executor.SlurmExecutor`](../../deployments/adapters/vsc/cell_executor.py). It is the generic `sbatch` executor plus the Mindwell cell runner `scripts/slurm/framework_cell.slurm`.

## Building a decision runtime

The [runtime recipe](../../deployments/adapters/vsc/runtime_profiles.py) resolves the registered model, package extra and exact torch and torchvision pairing. The wheel check and the image builder consume the same recipe. The selected checkout must contain the extra. A new model's token jobs depend on its image build and use that image. Existing models with archived token audits keep the original controller or model environment. Runtime activation verifies the container seal through the registry.

The build job checks the deployment status on the main checkout, then resolves the model, checkpoint and final seal from the selected execution checkout. An image build is a preparation step. Native contracts still determine whether the runtime can be used.

## Planning a study run

The planner fixes the cohort, arm list, hardware requirements and frozen source in a checksummed manifest. To measure a qualification fold, use `--profile-fold`. To plan a production comparison, pass an absolute path to the immutable B0 review that authorizes it. For example, on a configured Mindwell CPU worker, use

```bash
python -m decisionlift.platform.vsc.benchmark_jobs \
  --cohort open_weight --phase B1 --model linear \
  --b0-release "$REVIEW" --workers 4 --concurrency 2 --write
```

This command writes one or more resource-specific manifests and prints the corresponding Slurm commands. Review the complete index coverage and the resource estimate before submitting. Dispatch verifies the pinned review digest, phase, predictor, provider membership, cohort and execution source. Each worker verifies the evidence, runtime and input identities before fitting. The [sizing logic](../evaluations/common/benchmark_sizing.py) uses measured profiles and preserves the full test-fold cost at small training budgets.

Publish completed dataset records to durable storage before retiring a working copy. A retry should use the original manifest and only affected indices. Keep scheduler receipts, publication reports and the exact evidence chain together. The site-specific operational history stays outside the package.
