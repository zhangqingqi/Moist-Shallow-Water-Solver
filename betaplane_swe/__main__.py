"""Command-line entry point: `python -m betaplane_swe <exp_name>`.

Available experiments are defined in `betaplane_swe.experiments`.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Sequence


_EXPERIMENTS = {
    "exp1_dry_gill": "betaplane_swe.experiments.exp1_dry_gill",
    "exp2_moist_tracer": "betaplane_swe.experiments.exp2_moist_tracer",
    "exp3_moving_heating": "betaplane_swe.experiments.exp3_moving_heating",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m betaplane_swe")
    parser.add_argument(
        "experiment",
        choices=sorted(_EXPERIMENTS.keys()),
        help="Experiment to run.",
    )
    parser.add_argument("--Nx", type=int, default=None)
    parser.add_argument("--Ny", type=int, default=None)
    parser.add_argument("--T-end", type=float, default=None, dest="T_end")
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip per-snapshot figure output (NetCDF still saved).",
    )
    args = parser.parse_args(argv)

    mod = importlib.import_module(_EXPERIMENTS[args.experiment])
    mk = getattr(mod, "make_config")

    kwargs = {}
    if args.Nx is not None:
        kwargs["Nx"] = args.Nx
    if args.Ny is not None:
        kwargs["Ny"] = args.Ny
    if args.T_end is not None:
        kwargs["T_end"] = args.T_end
    cfg = mk(**kwargs)
    if args.no_figures:
        cfg.save_figures = False

    from .run_case import run as _run

    _run(cfg)
    return 0


if __name__ == "__main__":      # pragma: no cover
    sys.exit(main())
