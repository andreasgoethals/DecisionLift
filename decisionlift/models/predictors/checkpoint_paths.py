"""Resolve reviewed predictor assets on the filesystem used by the current job.

Configurations may name durable PROJECT paths. Mindwell executes the CPU-staged
copy under native GPFS instead; a configuration path never authorizes bulk reads
from a different filesystem or an unreviewed external asset tree.
"""

import os
from pathlib import Path

from decisionlift.core import platform
from decisionlift.core.utils.serialization import file_sha256

# POSIX ctime records changes. Windows ctime records creation, so a same-size
# replacement with a restored mtime must be verified from bytes on Windows.
_VERIFIED = {}
_CACHEABLE = os.name != "nt"


def _identity(path):
    info = path.stat()
    return (str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)


def verified_sha256(path):
    path = Path(path).resolve()
    key = _identity(path)
    if _CACHEABLE and key in _VERIFIED:
        return _VERIFIED[key]
    checksum = file_sha256(path)
    if _identity(path) != key:
        raise ValueError("Predictor checkpoint changed during verification")
    if _CACHEABLE:
        _VERIFIED[key] = checksum
    return checksum


def checkpoint_path(value):
    return platform.predictor_checkpoint(value)


def model_checkpoint_argument(value):
    return platform.publisher_checkpoint(value)
