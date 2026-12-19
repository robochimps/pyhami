"""The vibrational-spectrum benchmark scripts still run.

Each script in ``benchmarks/`` is run in a subprocess with ``--smoke``: a tiny
basis and grid (the ``smoke`` entries of ``benchmarks/data/vib_reference.json``).
This checks that the scripts work with the current API (coordinates,
transformations, PES, KEO, utils); the energies are not compared.  The full
comparison with the paper is ``python benchmarks/<molecule>_compute_vib_spectra.py``.

The iResNet weights are downloaded from HuggingFace on first use, so the smoke
runs need network access once (afterwards the HuggingFace cache is used).
Each takes roughly 10-60 s, most of it JIT compilation.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks"
MOLECULES = ["h2s", "hcn", "h2co"]


def test_reference_file_is_consistent():
    ref = json.loads((BENCH / "data" / "vib_reference.json").read_text())
    for name, mol in ref["molecules"].items():
        E = mol["energies"]
        assert len(E) == len(mol["reference_energies"]) == 100, name
        assert E[0] == 0.0 and all(a <= b for a, b in zip(E, E[1:])), name
        assert all(a in ref["masses"] for a in mol["atoms"]), name
        assert len(mol["basis"]["weights"]) == len(mol["basis"]["functions"]), name


@pytest.mark.parametrize("molecule", MOLECULES)
def test_benchmark_script_runs(molecule):
    pytest.importorskip("huggingface_hub")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, str(BENCH / f"{molecule}_compute_vib_spectra.py"), "--smoke"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0 and "SMOKE OK" in proc.stdout, (
        f"{molecule} smoke run failed (exit {proc.returncode})\n"
        f"--- stdout ---\n{proc.stdout[-4000:]}\n--- stderr ---\n{proc.stderr[-4000:]}")
