"""Resolve reviewed predictor assets on the filesystem used by the current job.

Configurations may name durable PROJECT paths. Mindwell executes the CPU-staged
copy under native GPFS instead; a configuration path never authorizes bulk reads
from a different filesystem or an unreviewed external asset tree.
"""

from pathlib import Path

from decisionlift.core import platform
from decisionlift.core.utils.serialization import file_sha256

# Immutable reviewed assets are hashed once per process, not once per fit. Any change
# to the file's identity (path, size, mtime, inode) forces a fresh full hash.
_VERIFIED = {}


def verified_sha256(path):
    path = Path(path).resolve()
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)
    if key not in _VERIFIED:
        _VERIFIED[key] = file_sha256(path)
    return _VERIFIED[key]


def checkpoint_path(value):
    return platform.predictor_checkpoint(value)


def model_checkpoint_argument(value):
    return platform.publisher_checkpoint(value)
