"""Rerun every validation script, in phase order, and report the time each took.

    uv run python validation/run_all.py                     (about half an hour)
    uv run python validation/run_all.py --skip-calibration  (reuse the committed draws)

Every result in ``validation/results/`` is exact or computed from a seeded generator, and
Monte Carlo and MCMC outputs are rounded to two significant figures, so a rerun on the same
platform reproduces them; CI checks that with ``git diff``. ``calibrate.py`` writes the
posterior draws (``posterior_draws.csv``, four significant figures) that the later phases
read; ``--skip-calibration`` reruns everything else from the committed draws, which is how
CI checks the later phases exactly. Figures go to ``docs/figures/`` and are not compared (fonts differ between platforms).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The studies run many tiny array operations; BLAS threads only add contention.
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
SCRIPTS = [
    ("model_checks.py", "Phase 2: the core model"),
    ("forward.py", "Phase 3: Sparta run forward"),
    ("calibrate.py", "Phase 4: fitting Sparta's decline"),
    ("shocks.py", "Phase 5: shocks and small numbers"),
    ("counterfactuals.py", "Phase 6: what it would have taken"),
    ("saiyans.py", "Phase 7: the Saiyans"),
]


def main() -> int:
    skip = "--skip-calibration" in sys.argv[1:]
    for name, title in SCRIPTS:
        if skip and name == "calibrate.py":
            print(f"== {title} (skipped: using the committed posterior draws)", flush=True)
            continue
        print(f"== {title}", flush=True)
        t0 = time.perf_counter()
        done = subprocess.run([sys.executable, str(HERE / name)], cwd=HERE.parent, env=ENV)
        if done.returncode:
            print(f"   {name} failed (exit {done.returncode})", flush=True)
            return done.returncode
        print(f"   done in {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
