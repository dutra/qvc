"""Reference density for standalone light-curve predictions."""
import numpy as np

TAU_PIVOT = 200.0
TAU_POPULATION_DAYS = 940.0
TAU_POPULATION_DEX = 0.55
DIRECT_REFERENCE = "jeffreys_tau_population_940d_0.55dex"
FIXED_DIRECT_REFERENCE = "fixed_interim_legacy"
HISTORICAL_DIRECT_REFERENCE = "historical_unversioned"


def reference_tau_center(pivot_days):
    """Reference center in log10(T/pivot_days), with T in rest-frame days."""
    return np.log10(TAU_POPULATION_DAYS / pivot_days)


def reference_log_prior(t, log_jeffreys, *, pivot_days):
    """Unnormalized logarithmic reference density, including Jeffreys once."""
    return (
        np.asarray(log_jeffreys, dtype=float)
        - 0.5 * ((t - reference_tau_center(pivot_days)) / TAU_POPULATION_DEX) ** 2
    )
