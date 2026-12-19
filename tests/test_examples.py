"""The scripts in ``examples/`` still run.

Each script is run in a subprocess from a temporary directory.  The slow ones
(training loops, large basis) are run with ``--smoke``, which shrinks the basis,
the quadrature grid and the number of epochs; the others run unchanged.  This
checks that the examples work with the current API; their results are not
compared.

``d2s_train_nlin_params.py`` and ``h2s_compute_rovib_spectra.py`` load the
pretrained H2S iResNet from HuggingFace, so they need network access once
(afterwards the HuggingFace cache is used).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"

# script -> extra command-line arguments
SCRIPTS = {
    "d2s_train_lin_params.py": ["--smoke"],
    "d2s_train_nlin_params.py": ["--smoke"],
    "h2co_compute_lin_params.py": [],
    "h2s_compute_rovib_spectra.py": ["--smoke"],
    "h2s_zmatrix_coordinates.py": [],
}


def test_every_example_is_listed():
    assert {p.name for p in EXAMPLES.glob("*.py")} == set(SCRIPTS)


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_example_runs(script, tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / script), *SCRIPTS[script]],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, (
        f"{script} failed (exit {proc.returncode})\n"
        f"--- stdout ---\n{proc.stdout[-4000:]}\n--- stderr ---\n{proc.stderr[-4000:]}")
