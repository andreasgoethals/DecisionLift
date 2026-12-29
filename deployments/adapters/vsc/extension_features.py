"""Native extension runs, isolated from the frozen cohort and its response stores.

The caller supplies the reviewed checkpoint receipt and full token audit. Pilot
and production use the same runtime settings but physically separate caches.
An allocation writes responses for one complete dataset. A CPU reader builds
both feature views only after verifying the completed store.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from itertools import batched
from pathlib import Path

from decisionlift.core import registry
from decisionlift.core.interfaces import check_decision_model
from decisionlift.core.utils import paths
from decisionlift.core.utils.acceptance import reviewed_acceptance
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.features.extraction.self_hosted import (
    SelfHostedClient,
    _runtime_settings,
    cached_batches,
    cached_evaluate,
    pilot_numbers,
)
from decisionlift.features.questions.provider import response_features
from decisionlift.features.questions.templates import TEMPLATE_VERSION
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.features import materialize_views
from decisionlift.features.stores.inputs import iter_prepared_inputs, prepared_request

STAGE = "before_extraction"
PROTOCOL = "decisionlift.extension.features.v1"


def check_audit(model, counter, audit):
    if (audit["provider"] != model.name or audit["implementation"] != model.implementation
            or audit["counter_id"] != counter.identity["counter_id"]
            or audit["status"] != "counted_all_inputs" or audit["exact_token_counts"] is not True
            or audit["complete_publisher_prompt_included"] is not True or audit["rows_removed"]
            or audit["overflow_unique_inputs"] or not audit["datasets"]
            or audit["context_limit"] != counter.limit):
        raise ValueError("Incomplete or incompatible native token audit")
    panel = {item["dataset_id"]: item for item in audit["datasets"]}
    if (len(panel) != len(audit["datasets"])
            or any(item["unique_inputs"] < 1 or item["overflow_unique_inputs"] for item in panel.values())
            or sum(item["unique_inputs"] for item in panel.values()) != audit["unique_inputs"]
            or sum(item["total_input_tokens"] for item in panel.values()) != audit["total_input_tokens"]):
        raise ValueError("Wrong dataset or token panel")
    return panel


def verify_checkpoint(folder, model, expected):
    """Match the CPU-hashed installation without rereading GB of weights on a GPU."""
    manifest = folder / "complete.json"
    if manifest.is_symlink() or file_sha256(manifest) != expected:
        raise ValueError("Changed checkpoint manifest")
    receipt = json.loads(manifest.read_bytes())
    if (model.revision != receipt["revision"] or model.model != receipt["model"]
            or folder.resolve() != folder or folder.name != model.revision):
        raise ValueError("Wrong pinned checkpoint")
    if any(f.is_symlink() or f.is_junction() for f in folder.rglob("*")):
        raise ValueError("Linked paths in checkpoint")
    actual = {f.relative_to(folder).as_posix() for part in ("tokenizer", "weights")
              for f in (folder / part).rglob("*") if f.is_file()}
    if not actual or set(receipt["files"]) != actual:
        raise ValueError("Unexpected checkpoint file set")
    # A model can pin a single safetensors file in addition to the installation receipt.
    expected_weights = getattr(model, "checkpoint_settings", {}).get("weights_sha256")
    if expected_weights is not None and (
        receipt["files"].get("weights/model.safetensors", {}).get("sha256") != expected_weights
    ):
        raise ValueError("Wrong pinned weight digest")
    for name in actual:
        f = folder / name
        info = f.stat()
        attributes = [info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns]
        if f.resolve() != f or attributes != receipt["files"][name]["signature"]:
            raise ValueError("Unverified checkpoint file")


def _check_token_ledger(db, audit_id):
    row = db.execute("SELECT recipe_json FROM identity WHERE id=1").fetchone()
    if not row or digest(json.loads(row[0])) != audit_id:
        raise ValueError("Token database is bound to another audit")


def _sglang_owner():
    """Trust only the process this allocation started on the publisher's fixed port."""
    import psutil

    raw = os.environ.get("DECISIONLIFT_SGLANG_PID", "")
    if not raw.isdecimal() or int(raw) <= 0:
        raise RuntimeError("The launch script must supply its live SGLang listener PID")
    process = psutil.Process(int(raw))
    job = "job_" + os.environ["SLURM_JOB_ID"]

    def groups(pid):
        lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        return {line for line in lines if job in line.split(":", 2)[-1].split("/")}

    current = groups("self")
    if not current or current != groups(process.pid):
        raise RuntimeError("The SGLang listener must belong to this Slurm job step")
    if not any(conn.status == psutil.CONN_LISTEN and conn.laddr == ("127.0.0.1", 30000)
               for conn in process.net_connections(kind="tcp4")):
        raise RuntimeError("This job's SGLang process does not own the loopback listener")
    return process


def _guard_server(predict, owner):
    """Stop when the original process exits, even if a different job reuses its port."""
    import psutil

    def check():
        if not owner.is_running() or owner.status() == psutil.STATUS_ZOMBIE:
            raise RuntimeError("SGLang listener exited during feature extraction")

    def guarded(*args, **kwargs):
        check()
        answer = predict(*args, **kwargs)
        check()
        return answer

    check()
    return guarded


class ExtensionClient(SelfHostedClient):
    """The normal request, token, prediction and decoding contract for staged weights."""

    def __init__(self, provider, folder, checkpoint, audit, counts, *, runtime_id, execute=False):
        if (execute is not True or not paths.on_cluster() or not os.environ.get("SLURM_JOB_ID")
                or os.environ.get("SLURM_CLUSTER_NAME") != "mindwell" or not __debug__
                or os.environ.get("SLURM_JOB_PARTITION") != "gpu_b200" or not runtime_id):
            raise RuntimeError("Explicit execution in a native B200 allocation is required")
        # The launcher pins its own cache paths. Never replace those with a
        # shared default, or allow implicit downloads or checkpoint bytecode.
        sys.dont_write_bytecode = True
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        import torch

        from extensions.decision_models._shared import Counter

        if torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected one B200")
        self.torch = torch
        self.provider = provider
        plugin = registry.decision_model(provider)
        check_decision_model(plugin)
        if plugin.family != "local_candidate" or plugin.name != provider:
            raise ValueError("Only opt-in candidate releases use this deployment")
        verify_checkpoint(folder, plugin, checkpoint)
        self.counter = Counter(plugin, folder / "tokenizer")
        self.panel = check_audit(plugin, self.counter, audit)
        if file_sha256(counts) != audit["database_sha256"]:
            raise ValueError("The token count database changed")
        self.counts = Path(counts).resolve(strict=True)
        with closing(sqlite3.connect(self.counts.as_uri() + "?mode=ro", uri=True)) as db:
            _check_token_ledger(db, audit["audit_id"])
        self.audit_id = audit["audit_id"]
        pinned = dict(batch_size=1, checkpoint_sha256=checkpoint, counter_id=audit["counter_id"],
                      protocol=PROTOCOL, runtime_sha256=runtime_id, torch_cuda=torch.version.cuda,
                      implementation=plugin.implementation,
                      packages={p.metadata["Name"]: p.version for p in importlib.metadata.distributions()
                                if p.metadata["Name"]})
        start = time.monotonic()
        # The shared client enters inference mode around each prediction. Load
        # ordinary parameters so a runtime can initialise buffers between calls.
        owner = _sglang_owner() if plugin.checkpoint_settings.get("backend") == "sglang" else None
        loaded = plugin.load(folder / "weights", self.counter, plugin.checkpoint_settings, torch)
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic() - start
        self.model = loaded.model if owner is None else _guard_server(loaded.model, owner)
        self.settings = dict(provider=provider, model=plugin.model, version=plugin.revision,
                             template_version=TEMPLATE_VERSION, api_mapping_version=provider + "-self-hosted-v1",
                             request_configuration=_runtime_settings(pinned, loaded))


def identity(settings, audit_id, panel):
    return dict(provider=settings["provider"], settings_sha256=digest(settings), token_audit_id=audit_id,
                inputs_sha256=digest(panel), protocol=PROTOCOL)


def _records(item, settings, numbers=None):
    dataset = item["dataset_id"]
    path = paths.dataset_question_path(dataset)
    if file_sha256(path) != item["input_file_sha256"]:
        raise ValueError("Prepared input file differs from the native audit")
    for row in iter_prepared_inputs(path, input_set_id=item["input_set_id"], input_numbers=numbers):
        yield row["input_no"], prepared_request(row, settings=settings, provenance={"dataset_id": dataset})


def pilot(client, directory, *, maximum=1000):
    """Exercise all datasets and reopen each pilot response store before acceptance."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Invalid native pilot budget")
    selection = {
        dataset: pilot_numbers(paths.dataset_question_path(dataset), client.counts, dataset,
                               input_set_id=item["input_set_id"])
        for dataset, item in client.panel.items()
    }
    total = sum(map(len, selection.values()))
    if not selection or not all(selection.values()) or total > maximum:
        raise ValueError("Invalid native pilot budget")
    directory = paths.require_project_output(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    rows = {}
    with closing(sqlite3.connect(Path(client.counts).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for dataset, item in client.panel.items():
            numbers = selection[dataset]
            store = directory / (dataset + ".sqlite3")
            cache = ResponseCache(store, dataset)
            seen = rows[dataset] = {}
            for number, request in _records(item, client.settings, numbers):
                if cached_evaluate(cache, client, request) != "completed":
                    raise ValueError("Pilot responses must come from this allocation")
                raw = cache.get_many([request])[request.cache_key]
                count, = db.execute("SELECT input_tokens FROM counts WHERE dataset_id=? AND input_no=?",
                                    (dataset, number)).fetchone()
                if raw["usage"]["input_tokens"] != count:
                    raise ValueError("Pilot response differs from the exact token count")
                response_features(request, raw)
                seen[str(number)] = digest(raw["answers"])
            if set(map(int, seen)) != set(numbers):
                raise ValueError("Pilot omitted an input")
    return dict(calls=total, seconds=time.monotonic() - started, responses=rows)


def _approval(review, expected, dataset):
    body = reviewed_acceptance(review, stage=STAGE, expected=expected)
    for check in ("quota_verified", "backup_verified", "throughput_reviewed", "robustness_reviewed"):
        if body.get(check) is not True:
            raise ValueError(f"Unverified admission requirement: {check}")
    # The receipt binds exactly one dataset to one scalar request limit.
    if body.get("admitted_datasets") != [dataset]:
        raise ValueError("Dataset is outside this reviewed wave")
    if type(body.get("limit_requests")) is not int or body["limit_requests"] < 1:
        raise ValueError("Missing or invalid request limit")
    return body


def _verified_requests(cache, client, records, *, resuming):
    if not resuming:
        yield from cached_batches(cache, client, records, 1)
        return
    # Group lookups on a resume. Keep a durable commit per new GPU answer.
    for batch in batched(records, 256):
        hits = cache.get_many(batch, record_origins=True)
        for request in batch:
            if request.cache_key in hits:
                response_features(request, hits[request.cache_key])
                yield "cache_hit"
            else:
                yield from cached_batches(cache, client, [request], 1)


@contextmanager
def _store_lock(path):
    """Exclude legacy workers and the shared compaction and transfer writers."""
    with (file_lock(path.with_suffix(".extraction.lock"), timeout=1),
          file_lock(path.with_suffix(".lock"), timeout=1)):
        yield


def _record_allocation(path, dataset, review_hash, *, resuming):
    """Keep the Slurm identifiers of failed starts until the final receipt exists."""
    marker = path.with_suffix(".attempts.json")
    if marker.is_symlink() or marker.resolve() != marker:
        raise ValueError("Unexpected attempt record location")
    trace = dict(settings_sha256=path.parent.name, dataset=dataset, approval=review_hash)
    attempts = []
    if marker.exists():
        saved = json.loads(marker.read_bytes())
        attempts = saved.pop("allocations")
        if not resuming or saved != trace or not isinstance(attempts, list):
            raise ValueError("Previous attempt belongs to a different campaign")
    current = dict(job_id=os.environ["SLURM_JOB_ID"], restart=int(os.environ.get("SLURM_RESTART_COUNT", 0)))
    if not attempts or attempts[-1] != current:
        attempts.append(current)
        write_json(marker, dict(trace, allocations=attempts))
    return attempts


def extract(client, dataset, review, root):
    """Stop at a complete dataset. Interrupted stores resume against the same settings."""
    expected = identity(client.settings, client.audit_id, client.panel)
    item = client.panel[dataset]
    review_hash = file_sha256(review)
    approval = _approval(review, expected, dataset)
    if review_hash != file_sha256(review):
        raise ValueError("Approval changed while checking the feature review")
    limit = approval.get("limit_requests")
    if limit != item["unique_inputs"]:
        raise ValueError("Review must specify the exact request limit for this dataset")
    folder = paths.require_project_output(Path(root)) / expected["settings_sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (dataset + ".sqlite3")
    if folder.resolve().parent != Path(root).resolve() or path.resolve() != path or path.parent != folder:
        raise ValueError("Unrecognised response location")
    started = time.monotonic()
    with _store_lock(path):
        resuming = path.exists()
        receipt = path.with_suffix(".json")
        if receipt.is_symlink() or (
            not resuming and (receipt.exists() or path.with_suffix(".attempts.json").exists())
        ):
            raise ValueError("Inconsistent response receipt or store")
        prior = json.loads(receipt.read_bytes()) if receipt.is_file() else None
        if receipt.exists() and (
            not isinstance(prior, dict)
            or any(prior.get(k) != v for k, v in expected.items())
            or prior.get("dataset") != dataset
            or prior.get("approval") != review_hash
        ):
            raise ValueError("Previous receipt belongs to a different campaign")
        cache = ResponseCache(path, dataset, compact_if_new=True)
        allocations = _record_allocation(path, dataset, review_hash, resuming=resuming)

        def requests():
            for n, (_, request) in enumerate(_records(item, client.settings)):
                if n >= limit:
                    raise ValueError("Prepared inputs exceed the approved request limit")
                yield request

        completed = reused = 0
        with cache.serial_session() as session:
            for status in _verified_requests(session, client, requests(), resuming=resuming):
                if status not in {"cache_hit", "completed"}:
                    raise RuntimeError("Incomplete response store")
                completed += status == "completed"
                reused += status == "cache_hit"
                if (completed + reused) % 500 == 0:
                    print(dataset, completed, reused, flush=True)
        if completed + reused != item["unique_inputs"]:
            raise ValueError("Wrong number of completed requests")
        report = dict(**expected, settings=client.settings, dataset=dataset, completed=completed,
                      reused=reused, seconds=time.monotonic() - started, load_seconds=client.load_seconds,
                      job_id=os.environ["SLURM_JOB_ID"], approval=review_hash, allocations=allocations)
        if prior is not None:
            # An idempotent audit must not replace the original job and timing.
            if not completed:
                path.with_suffix(".attempts.json").unlink()
                return report
            attempts = prior.pop("previous_attempts", [])
            report["previous_attempts"] = [*attempts, prior]
        write_json(receipt, report)
        path.with_suffix(".attempts.json").unlink()
        return report


def publish_views(root, review, audit, dataset):
    """Build both representations on CPU and verify every cached token count."""
    from decisionlift.evaluations.common.study_export import require_export_allocation

    require_export_allocation("candidate features")
    settings_hash = json.loads(Path(review).read_bytes())["settings_sha256"]
    panel = {i["dataset_id"]: i for i in audit["datasets"]}
    item = panel[dataset]
    folder = paths.require_project_output(Path(root)) / settings_hash
    path = folder / (dataset + ".sqlite3")
    if (folder.resolve().parent != Path(root).resolve() or path.parent != folder or not path.is_file()
            or path.resolve() != path or path.with_suffix(".json").is_symlink()):
        raise ValueError("Unrecognised response location")
    with _store_lock(path):
        report = json.loads(path.with_suffix(".json").read_bytes())
        settings = report["settings"]
        expected = identity(settings, audit["audit_id"], panel)
        # Loading the declaration (never the weights) enables the same rounding
        # and validation rules on the CPU as in the GPU worker.
        provider = settings["provider"]
        plugin = registry.decision_model(provider)
        if (plugin.family != "local_candidate" or plugin.name != provider
                or (plugin.model, plugin.revision) != (settings["model"], settings["version"])
                or plugin.implementation != settings["request_configuration"]["implementation"]
                or audit["provider"] != provider or audit["implementation"] != plugin.implementation):
            raise ValueError("Publication requires the qualified candidate implementation")
        approval = _approval(review, expected, dataset)
        if approval.get("limit_requests") != item["unique_inputs"]:
            raise ValueError("Wrong request limit for publication")
        if (report["approval"] != file_sha256(review) or report["dataset"] != dataset
                or report["completed"] + report["reused"] != item["unique_inputs"]
                or any(report[k] != v for k, v in expected.items())):
            raise ValueError("Different extraction receipt")
        cache = ResponseCache(path, dataset)
        counts = Path(audit["counts_database"]).resolve(strict=True)
        if file_sha256(counts) != audit["database_sha256"]:
            raise ValueError("Changed exact count database")
        with closing(sqlite3.connect(counts.as_uri() + "?mode=ro", uri=True)) as db:
            _check_token_ledger(db, audit["audit_id"])
            rows = db.execute("SELECT input_no,input_tokens FROM counts WHERE dataset_id=? ORDER BY input_no",
                              (dataset,))
            total = 0
            pairs = zip(_records(item, settings), rows, strict=True)
            for batch in batched(pairs, 256):
                found = cache.get_many(request for (_, request), _ in batch)
                for (n, request), (index, cost) in batch:
                    raw = found.get(request.cache_key)
                    if not raw or n != index or raw["usage"]["input_tokens"] != cost:
                        raise ValueError("Reopened store does not reproduce token audit")
                    response_features(request, raw)
                    total += cost
        if total != item["total_input_tokens"]:
            raise ValueError("Token accounting mismatch")
        views = materialize_views(dataset, settings, cache, item["input_set_id"],
                                  destination=path, record_manifest=False)
        if set(views) != {"joint", "per_column"}:
            raise ValueError("Incomplete feature views")
        receipt = dict(**report, views=views, tokens=total, publisher_job=os.environ["SLURM_JOB_ID"])
        write_json(path.with_suffix(".views.json"), receipt)
        return receipt
