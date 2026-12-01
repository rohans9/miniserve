"""Process-level memory readings."""

from __future__ import annotations

import resource
import subprocess
import sys


def peak_rss_bytes() -> int:
    """Peak resident set size of this process (bytes on macOS, kilobytes elsewhere)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def current_rss_bytes() -> int:
    import os

    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True
    )
    return int(out.stdout.strip()) * 1024
