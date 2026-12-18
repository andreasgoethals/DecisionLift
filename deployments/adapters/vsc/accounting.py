"""Conservative allocation evidence for recovery and retirement."""

import re

_FINAL = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "TIMEOUT",
})


def diagnostic_tail(value):
    """TimeoutExpired can carry raw bytes even when subprocess text mode was requested."""
    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value or "")
    return text[-4096:]


def terminal_state(value: str) -> str | None:
    """Keep unknown, truncated and potentially requeued allocations pending."""
    state = value.strip()
    if re.fullmatch(r"CANCELLED by [0-9]+", state):
        return "CANCELLED"
    return state if state in _FINAL else None
