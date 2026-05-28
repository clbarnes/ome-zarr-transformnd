import pytest
import os
import sys
from pathlib import Path
import subprocess as sp
import logging

logger = logging.getLogger(__name__)

dingus_path = Path(__file__).resolve().parent.parent / "scripts" / "transform_dingus.py"


def get_case_names():
    result = sp.run(
        ["oztc", "--list-cases"], capture_output=True, text=True, check=True
    )
    return result.stdout.strip().splitlines()


@pytest.mark.parametrize(["case"], [[name] for name in get_case_names()])
def test_conformance(case):
    result = sp.run(
        [
            "oztc",
            "-vvv",
            "--include-exact",
            case,
            "--",
            sys.executable,
            os.fspath(dingus_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        logger.warning(result.stderr)
    assert result.returncode == 0
