"""Compatibility path of `decisionlift.evaluations.contracts.fixtures`.

Frozen execution sources still run `python -m decisionlift.evaluations.common.predictor_contracts`;
that entry point keeps working. Imports of this module resolve to the framework module itself,
so attributes read or patched here are the framework's.
"""

import sys

from decisionlift.evaluations.contracts import fixtures as _fixtures

if __name__ == "__main__":
    _fixtures.main()
else:
    sys.modules[__name__] = _fixtures
