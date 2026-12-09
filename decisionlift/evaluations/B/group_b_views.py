"""Compatibility path: the paper's Group B figure tables moved to `study.group_b_views`.

Executed B notebooks still import this name. In a study checkout it is the same module object
as `study.group_b_views` (so patches and identities agree); an installed framework without the
study has no such tables and fails with a clear message. New code imports the study module.
"""

import sys
from importlib import import_module

try:
    sys.modules[__name__] = import_module("study.group_b_views")
except ModuleNotFoundError as error:  # pragma: no cover - installed framework without the study
    if error.name != "study":
        raise
    raise ImportError("decisionlift.evaluations.B.group_b_views moved to the paper's study.group_b_views; "
                      "run from the study checkout") from error
