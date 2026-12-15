"""Conservative allocation evidence for recovery and retirement."""

import re

_FINAL = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "TIMEOUT",
})


def terminal_state(value: str) -> str | None:
    """Keep unknown, truncated and potentially requeued allocations pending."""
    state = value.strip()
    if re.fullmatch(r"CANCELLED by [0-9]+", state):
        return "CANCELLED"
    return state if state in _FINAL else None
