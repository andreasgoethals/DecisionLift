"""Check one allocated job and resolve its paths in one model-interpreter startup."""

import argparse
import json
import os
import sys

from decisionlift.core.utils import paths
from decisionlift.platform.vsc import require_import_origin
from decisionlift.platform.vsc.freeze import check_if_present
from decisionlift.platform.vsc.preflight import storage_policy_failures
from decisionlift.platform.vsc.scheduling import reject_a100_allocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-array", nargs=3, metavar=("MANIFEST", "SHA256", "INDEX"))
    args = parser.parse_args()
    require_import_origin()
    reject_a100_allocation()
    if failures := storage_policy_failures(os.environ.get("SLURM_CLUSTER_NAME")):
        raise RuntimeError("\n".join(failures))
    dataset = None
    if args.benchmark_array:
        from decisionlift.platform.vsc.benchmark_jobs import array_item

        # array_item checks the freeze itself. Dispatch still independently
        # reopens the manifest and verifies the source before running the fit.
        path, expected, index = args.benchmark_array
        body, task = array_item(path, expected, int(index))
        frozen = body["frozen"]
        dataset = paths.output_component(task["dataset_id"])
        cpus = os.environ.get("SLURM_CPUS_PER_TASK", "")
        if not cpus.isascii() or not cpus.isdecimal() or int(cpus) < 1:
            raise RuntimeError("Benchmark arrays require a positive SLURM_CPUS_PER_TASK allocation")
        threads = body["threads_per_worker"]
        workers = task["workers"]
        if (type(threads) is not int or type(workers) is not int or min(threads, workers) < 1
                or threads * workers > int(cpus)):
            raise RuntimeError("Benchmark worker plan exceeds the CPU allocation")
    else:
        frozen = check_if_present()
    # Keep diagnostics in the job log and reserve stdout for literal values.
    print(json.dumps(frozen), file=sys.stderr)
    print(paths.checkpoints_dir())
    if dataset is not None:
        print(dataset)
        print(threads)


if __name__ == "__main__":
    main()
