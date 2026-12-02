from pathlib import Path
from tempfile import TemporaryDirectory


def temporary_workspace():
    return TemporaryDirectory(
        prefix='.codeagent-test-', dir=Path(__file__).resolve().parents[1]
    )
