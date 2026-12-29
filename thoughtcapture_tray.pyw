"""Windowless launcher for the ThoughtCapture tray app (used by Start with Windows).

Runs under pythonw.exe so no console window appears. The repository root is
added to sys.path explicitly because Windows starts Run-key commands without a
working directory guarantee.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from thoughtcapture.tray import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
