"""Run the same XPU availability check used by TP5VAC."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import report

if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False))
