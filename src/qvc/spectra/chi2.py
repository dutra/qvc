"""Provenance for fitted-scale spectral and photometric residual statistics."""

import numpy as np

CHI2_DEFINITION = "fitted_sigma_v1"
CHI2_COLUMNS = ("sed_reduced_chi2", "spectroscopy_reduced_chi2", "joint_reduced_chi2")


def has_fitted_chi2(table):
    """Check per-row provenance. Old unqualified fields can hold fixed-floor values."""
    return "chi2_definition" in table and np.all(
        np.asarray(table["chi2_definition"], dtype=str) == CHI2_DEFINITION
    )


def require_fitted_chi2(table):
    """Guard only operations that consume the fitted chi-square."""
    if not has_fitted_chi2(table):
        raise ValueError(
            "Spectral chi-square requires chi2_definition=fitted_sigma_v1 for every row. "
            "Re-predict the original posterior bundles with fitted likelihood scales "
            "before using these diagnostics. Old fixed-floor values cannot be converted."
        )
