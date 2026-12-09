"""Compatibility path of `decisionlift.evaluations.contracts.checks` (static component checks)."""

import sys

from decisionlift.evaluations.contracts import checks as _checks

sys.modules[__name__] = _checks
