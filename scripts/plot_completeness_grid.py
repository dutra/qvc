"""Reproduce the QVC completeness figure using a saved LF count grid and MAP catalog."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from qvc.hubble.paper_diagnostics import COMPLETENESS_STEM, plot_completeness_grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lf-grid", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(COMPLETENESS_STEM))
    args = parser.parse_args(argv)
    with np.load(args.lf_grid) as grid:
        mag_edges, z_edges, expected = (grid[key] for key in ("mag_edges", "z_edges", "expected"))
    catalog = pd.read_csv(args.catalog, usecols=["oid", "z", "m", "dust", "f_host_psf_g"])
    if not catalog.oid.is_unique:
        raise ValueError("Expected one MAP row per object")
    sample = catalog[(catalog.f_host_psf_g < 0.2) & (catalog.dust < 0.5)]
    observed = np.histogram2d(sample.m + sample.dust, sample.z, bins=(mag_edges, z_edges))[0]
    width = (0.1 / np.diff(mag_edges).mean(), 0.3 / np.diff(z_edges).mean())
    print(f"{len(sample):,} AGNs after cuts, {int(observed.sum()):,} in the LF grid")
    plot_completeness_grid(
        mag_edges,
        z_edges,
        gaussian_filter(observed, width, mode="nearest"),
        gaussian_filter(expected, width, mode="nearest"),
        args.output,
    )


if __name__ == "__main__":
    main()
