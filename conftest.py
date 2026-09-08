"""Put both import roots on sys.path so one pytest run covers the whole study.

Tests for the analysis layer import `analysis.*` from the repository root;
tests for the training and testbed layers import `src.*` and `testbed.*`
from deepracer/. Without this, no single invocation can import both.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / 'deepracer'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
