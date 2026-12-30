"""Check effective importance counts at the final population, never per proposal."""
import sys
import numpy as np

# Flag low support for manual refinement. This is not a convergence criterion.
MIN_INTEGRATION_ESS = 100


def check_integration(object_ids, lc_ess, selection_ess, *, label="Hubble fit"):
    """Report weak final integrals and return a short figure annotation, if any."""
    ids = np.asarray(object_ids)
    if ids.ndim != 1:
        raise ValueError("Expected one object ID per retained AGN")
    details, entries = [], []
    flagged = np.zeros(len(ids), dtype=bool)
    for name, ess in (("LC", lc_ess), ("selection", selection_ess)):
        values = np.asarray(ess, dtype=float)
        if values.shape != ids.shape:
            raise ValueError(f"{name} ESS and retained IDs have different shapes")
        bad = ~np.isfinite(values) | (values < MIN_INTEGRATION_ESS)
        flagged |= bad
        if bad.any():
            worst = np.flatnonzero(bad)[np.argmin(np.where(np.isfinite(values[bad]), values[bad], -np.inf))]
            value = f"{values[worst]:.1f}" if np.isfinite(values[worst]) else "invalid"
            details.append(f"{name} {bad.sum():,} (min {value})")
            entries.append(f"{name} worst ID {ids[worst]}")
    if not entries:
        return None
    message = (f"WARNING   Integration ESS < {MIN_INTEGRATION_ESS} or invalid   |   "
               f"{flagged.sum():,}/{len(ids):,} AGNs   |   " + "   ".join(details))
    print(f"{label}   {message}   {'   '.join(entries)}. Check integration before interpretation.",
          file=sys.stderr, flush=True)
    return message


def annotate_integration(fig, message, *, y=0.012):
    """Place a persistent, printable warning outside the residual panels."""
    if message:
        return fig.text(.5, y, message, ha="center", va="bottom", fontsize=9,
                        weight="bold", color="#93233B", zorder=100,
                        bbox=dict(facecolor="#FFF1EA", edgecolor="none", pad=2.5))


def report_frame(fig, df, clipped=None):
    """Read the two final ESS columns from the aligned conditional EIV fit."""
    fields = ("eiv_lc_ess", "eiv_selection_ess")
    if not any(k in df for k in fields):
        return
    if not all(k in df for k in fields):
        raise ValueError("Both final EIV ESS columns are required")
    kept = df if clipped is None else df.loc[~np.asarray(clipped, dtype=bool)]
    message = check_integration(kept["object_id"], *(kept[k] for k in fields))
    if message:
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.04)
        return annotate_integration(fig, message)
