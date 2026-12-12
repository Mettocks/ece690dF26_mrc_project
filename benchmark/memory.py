"""Peak resident memory of the current process (Linux), for the client/server reports.

VmHWM in /proc/self/status is the peak resident set size. Writing "5" to
/proc/self/clear_refs resets it to the current RSS (Linux >= 4.0), which
gives a per-layer peak. Where /proc is missing, getrusage's ru_maxrss
(whole-process peak only) is used.
"""

from __future__ import annotations

import resource
import sys
from pathlib import Path

_STATUS = Path("/proc/self/status")
_CLEAR_REFS = Path("/proc/self/clear_refs")


def _status_kib(field: str):
    try:
        for line in _STATUS.read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def rss_bytes() -> int | None:
    kib = _status_kib("VmRSS")
    return None if kib is None else kib * 1024


def peak_bytes() -> int:
    """Peak RSS since process start (or since the last reset_peak)."""
    kib = _status_kib("VmHWM")
    if kib is not None:
        return kib * 1024
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss if sys.platform == "darwin" else maxrss * 1024


def reset_peak() -> bool:
    """Reset VmHWM to the current RSS. Returns False if the kernel refuses."""
    try:
        _CLEAR_REFS.write_text("5")
        return True
    except OSError:
        return False


class PeakTracker:
    """Per-phase peaks plus the whole-process peak, which survives the resets.

    ``phase()`` returns the peak RSS since the previous call (or since start)
    and resets the counter for the next phase; ``overall`` is the largest
    peak seen in any phase.
    """

    def __init__(self):
        self.overall = peak_bytes()
        self.per_phase = reset_peak()

    def phase(self) -> int:
        peak = peak_bytes()
        self.overall = max(self.overall, peak)
        if self.per_phase:
            reset_peak()
        return peak
