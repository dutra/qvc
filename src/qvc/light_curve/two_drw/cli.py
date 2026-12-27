"""Fit a prepared object without importing the JAX workflows."""

from pathlib import Path
import argparse

from .design import Design
from .fit import fit, save
from .priors import DEFAULT_MODEL, MODELS


def add_arguments(parser):
    parser.add_argument(
        "--design", type=Path, help="Calibrated signed total-PSF two-DRW design (.npz)"
    )
    parser.add_argument(
        "--output-fit", type=Path, help="Destination for one two-DRW fit (.npz)"
    )
    parser.add_argument(
        "--smc-power",
        type=int,
        default=10,
        help="Initial base-2 particle count per stream",
    )
    parser.add_argument(
        "--smc-max-power",
        type=int,
        default=13,
        help="Maximum base-2 particle count per stream",
    )
    parser.add_argument("--smc-seed", type=int, default=610726)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Independent two-DRW light-curve fit with calibrated total flux"
    )
    parser.add_argument("--model_variant", choices=MODELS, default=DEFAULT_MODEL)
    add_arguments(parser)
    args = parser.parse_args(argv)
    if not args.design or not args.output_fit:
        parser.error(
            "two-DRW fits need --design and --output-fit (see docs/notes/two_drw.md)"
        )
    if args.design.resolve() == args.output_fit.resolve():
        parser.error("input and output must differ")
    if args.output_fit.exists():
        parser.error("choose a new path for --output-fit")
    data = Design.load(args.design)
    result = fit(
        data,
        model=args.model_variant,
        power=args.smc_power,
        max_power=args.smc_max_power,
        seed=args.smc_seed,
    )
    save(result, args.output_fit)
    if "visit_ids" in result:
        print(
            f"Visits eligible for extra noise {len(result['visit_ids'])}  "
            f"Eligible measurements retained {len(result['visit_rows'])}"
        )
    print(
        f"{data.object_id}  {args.model_variant}  {result['nobs']} observations  "
        f"4 MAP starts  2 x {2**result['power']} particles  "
        f"minimum direct ESS {result['direct_stats'][1]:.1f}  {args.output_fit}"
    )
