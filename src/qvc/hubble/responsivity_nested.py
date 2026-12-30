"""Nested-sampling (dynesty) fit of the line and Balmer-continuum responsivities of the band-ratio dilution model.

Standalone analysis module: nothing in the pipeline imports it and it changes no existing behaviour. Data loading
(campaign h5 catalogs, master calibrated catalog band amplitudes) lives in a thin driver,
plots/band_ratio_campaign/test_plan/scripts/resp_nested_run.py; this module only needs plain arrays.

Model (the "tuner" form of the band-ratio campaign, tune_R_fe_bc_amounts.py / tp_common.py):

    K_b = cont'_b + sum_c R_c a_c share_c,b,     cont'_b = max(0, share_cont,b - sum_c (a_c - 1) share_c,b)

for components c = host, narrow, bc, fe, mg, civ, ciii, other (host and narrow R fixed at 0). With every amount
a_c = 1 this is the "R only" model. Per quasar the model ratio is log10(K_b / K_r) for b = u, g, i; per redshift
bin the model is the median over the bin's quasars (at least 3 finite values), as tp_common.bin_median.

Score (tp_common.score, "shape only"): one free offset per panel (u/r, g/r, i/r), errors e with a 0.01 dex floor
added in quadrature; chi2_nu = chi2 / (bins - 3).

Two likelihood modes:

* Per object (PerObjectData; the default of the driver): for quasar i the vector of its measured log ratios,
  d_ib = log10(sigma_b / sigma_r)_i with b in u, g, i (only the panels that quasar has), against
  m_ib = log10(K_b / K_r)_i + c_b, with the covariance (covariance="shared_r", default)

      C_i = diag(e_ib^2 + s_b^2) + (e_ir^2 + s_r^2) * ones,

  e_ib, e_ir = measurement error of the single-band amplitude log10 sigma (log_amp_error; no floor, no bin errors),
  s_b = optional free intrinsic scatter per panel (Prior(scatter=True)), s_r = optional intrinsic scatter of the
  r-band amplitude, shared by the panels of one quasar (Prior(scatter_r=True), off by default). The r-band amplitude
  is in all three ratios, so its error enters every element of C_i, once.
  covariance="independent" is the old treatment, for comparison only: C_i = diag(e_ib^2 + e_ir^2 + s_b^2).
  likelihood="gaussian" (default; multivariate normal per quasar, offsets marginalized analytically) or "student_t"
  (shared_r: one multivariate t per quasar with scale matrix C_i; independent: one univariate t per ratio; nu fixed
  (default 4) or fitted with Prior(fit_nu=True); offsets sampled). Both use the same normalized offset prior,
  c_b ~ Normal(OFFSET_PRIOR), so their ln Z are comparable. Smooth in the parameters, so dynesty's default sampler
  choice ('auto') is used.

* Binned medians (DilutionData): the current campaign score, kept as an explicit option for comparison.
  ln L = -chi2 / 2. The "ln Z" of this mode is NOT an evidence: the offsets are profiled (or integrated over an
  improper flat prior) and the Gaussian normalization is left out. summarize() therefore returns it as
  'profile_lnz_not_evidence' / 'flat_offset_lnz_not_evidence', never as 'logz'; use it only as a sampler diagnostic.
  offsets="profile" (default): each panel offset at its best (weighted-mean) value, as the score does.
  offsets="marginal": offsets integrated out analytically under a flat (improper) prior. For a Gaussian likelihood
    that is linear in the offset this adds sum_panels 0.5 ln(2 pi / sum_i w_i), w = 1/e_floor^2. The term only
    changes when the set of usable bins changes, so posteriors match "profile"; ln Z shifts by that constant (and
    by the flat prior's width, left out).

Why nested sampling: the model enters through binned *medians* over a few tens of quasars, so chi2 is piecewise
constant in small steps -- it jumps whenever a parameter moves a quasar's ratio across a bin median. The surface is
rugged at small scales; gradient-based samplers cannot use it and simplex/Powell optimisers stall in local steps.
dynesty with random-walk proposals ('rwalk') needs no gradients and averages over the steps.

Priors: truncated normals on [0, 1] for each R, centred on the literature responsivities; widths from the two
literature notes (docs/notes/line_responsivity_literature.md, docs/notes/bc_responsivity_literature.md), which give
recommended ranges, not measured spreads: sigma = half the range (range read as a rough 1-sigma interval).
Optional amounts a_fe, a_bc: LogNormal(0, ln 2) (median 1, x2 at 1 sigma). Off by default.

Per-object extensions (all off by default; x = a per-quasar covariate such as log L - median or z - median, given to
PerObjectData as covariates={"L": ..., "z": ...}):
  beta_R="L" or "z": R_c(x) = clip(R_c + beta_c x, 0, 1) for c in beta_R_comps (default bc, fe, other), beta_c ~ Normal(0, 0.3);
  beta_eta=("L",) / ("z",) / ("L", "z"): m_ib += beta_eta,x x log10(lambda_b / lambda_r), beta_eta ~ Normal(0, 0.3);
  sigma_R=True: quasar-to-quasar scatter of the responsivities, one common sigma_R ~ half-Normal(0.3), independent
    between quasars and between the six components, propagated linearly into C_i:
    C_i += sigma_R^2 sum_c J_c J_c^T, J_cb = (a_c / ln 10) (share_cb / K_b - share_cr / K_r) (shared r band included;
    truncation of R at [0, 1] neglected);
  eta_offsets=True: c_b = eta0 log10(lambda_b / lambda_r) + d_b instead of three free offsets (Student-t only).
Prior(table=..., width_scale=...) replaces the default centers and widths, name by name ("s", "c", "d", "beta_mg", ...).

A parameter that the chosen likelihood would not use is an error (check_compatible), never silently ignored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import stats
from scipy.special import gammaln, ndtr, ndtri

COMPS = ("host", "narrow", "bc", "fe", "mg", "civ", "ciii", "other")
GROUPS = {"host": ("f_host",), "narrow": ("f_narrow",), "bc": ("f_bc",), "fe": ("f_feii_uv", "f_feii_opt"),
          "mg": ("f_MgII",), "civ": ("f_CIV",), "ciii": ("f_CIII",), "other": ("f_Lya", "f_otherUV", "f_Balmer")}
R_NAMES = ("bc", "fe", "mg", "civ", "ciii", "other")
RATIO_BANDS = ("u", "g", "i")
REF_BAND = "r"
FLOOR = 0.01
DEFAULT_SIGMA = 0.2
LN2 = float(np.log(2.0))

# ------------------------------------------------------------------------------------------------ priors
# name, centre, sigma, lower, upper, source of the width.  Centres as set for this analysis (user, 1 Dec 2026).
R_PRIORS = [
    ("R_bc", 1.00, 0.25, 0.0, 1.0, "bc_responsivity_literature.md: best-supported R_BC 0.5-1.0 -> sigma 0.25 "
                                   "(that note's central value is 0.75; centre 1.0 as set)"),
    ("R_fe", 0.20, 0.30, 0.0, 1.0, "line_responsivity_literature.md: UV Fe II 0.2 (0-0.6) -> sigma 0.3 "
                                   "(optical Fe II 0.2-0.6 would give 0.2)"),
    ("R_mg", 0.45, 0.20, 0.0, 1.0, "line_responsivity_literature.md: Mg II 0.45 (0.3-0.7) -> sigma 0.2"),
    ("R_civ", 0.40, 0.25, 0.0, 1.0, "line_responsivity_literature.md: C IV 0.4 (0.2-0.7) -> sigma 0.25"),
    ("R_ciii", 0.40, 0.20, 0.0, 1.0, "line_responsivity_literature.md: C III] 0.4 (0.2-0.6) -> sigma 0.2"),
    ("R_other", 0.45, 0.25, 0.0, 1.0, "line_responsivity_literature.md: Lya, Si IV 0.45 (0.25-0.75) -> sigma 0.25 "
                                      "(Hb 0.35-0.8, Ha 0.25-0.65 similar)"),
]
AMOUNT_PRIORS = [
    ("a_fe", 1.0, LN2, 0.0, np.inf, "LogNormal(0, ln 2): median 1, x2 at 1 sigma (choice, not literature)"),
    ("a_bc", 1.0, LN2, 0.0, np.inf, "LogNormal(0, ln 2): median 1, x2 at 1 sigma (choice, not literature)"),
]


SCATTER_RANGE = (1e-3, 1.0)   # dex; LogUniform prior on the intrinsic scatters s_b (per panel) and s_r (shared r band)
OFFSET_PRIOR = (0.0, 0.5)     # dex; Normal prior (mean, sd) on every per-panel offset c_b, all per-object likelihoods
NU_RANGE = (1.0, 100.0)       # LogUniform prior on the Student-t degrees of freedom when fitted (fit_nu=True)


BETA_R_COMPS = ("bc", "fe", "other")   # default set; Prior(beta_R_comps=R_NAMES) gives a slope to all six
BETA_SIGMA = 0.3       # Normal(0, 0.3) per dex (L) or per unit redshift (z) on every beta
SIGMA_R_SCALE = 0.3    # half-Normal scale of the quasar-to-quasar responsivity scatter


class Params(NamedTuple):
    """One parameter vector split by role; None = not part of the prior."""
    model: np.ndarray            # R [+ a]
    s: np.ndarray | None = None  # per-panel intrinsic scatter (u, g, i)
    s_r: float | None = None     # shared r-band intrinsic scatter
    c: np.ndarray | None = None  # sampled panel offsets (u, g, i)
    nu: float | None = None      # Student-t degrees of freedom
    bR: tuple | None = None      # (covariate, {component: beta})
    beta_eta: tuple = ()         # ((covariate, beta), ...)
    sigma_R: float | None = None


class Prior:
    """Product prior; transform() maps the unit cube by the inverse CDF of each one-dimensional prior.

    Parameter order: R_bc, R_fe, R_mg, R_civ, R_ciii, R_other [, a_fe, a_bc] [, s_u, s_g, s_i] [, s_r]
    [, c_u, c_g, c_i] [, nu].
      R_*: truncated normal on [0, 1] (literature centre and width, R_PRIORS);
      a_*: LogNormal(0, ln 2) (amounts=True);
      s_*: LogUniform on SCATTER_RANGE dex, intrinsic scatter of the per-quasar log ratio (scatter=True);
      s_r: LogUniform on SCATTER_RANGE dex, intrinsic scatter of the r-band amplitude, common to the ratios of one
           quasar (scatter_r=True; off by default; needs covariance="shared_r");
      c_*: Normal(OFFSET_PRIOR) dex panel offsets (offsets_sampled=True; required by the Student-t likelihood, refused
           by the others: the Gaussian per-object likelihood marginalizes them under the same prior);
      nu: LogUniform on NU_RANGE, Student-t degrees of freedom (fit_nu=True; otherwise nu is fixed in the data)."""

    def __init__(self, amounts: bool = False, sigma_override: float | None = None, scatter: bool = False,
                 offsets_sampled: bool = False, fit_nu: bool = False, scatter_r: bool = False, beta_R: str | None = None,
                 beta_eta: tuple = (), sigma_R: bool = False,
                 beta_R_comps: tuple = BETA_R_COMPS, eta_offsets: bool = False, table: dict | None = None,
                 width_scale: float = 1.0):
        rows = R_PRIORS + (AMOUNT_PRIORS if amounts else [])
        if sigma_override is not None:
            rows = [(n, c, sigma_override if n.startswith("R_") else s, lo, hi, src + " [sigma overridden]")
                    for n, c, s, lo, hi, src in rows]
        if scatter:
            rows = rows + [(f"s_{b}", np.nan, np.nan, *SCATTER_RANGE, "LogUniform intrinsic scatter (dex)")
                           for b in RATIO_BANDS]
        if scatter_r:
            rows = rows + [("s_r", np.nan, np.nan, *SCATTER_RANGE, "LogUniform intrinsic scatter of the r band (dex)")]
        if offsets_sampled:
            rows = rows + [(f"c_{b}", *OFFSET_PRIOR, -np.inf, np.inf, "Normal panel offset (dex)") for b in RATIO_BANDS]
        if eta_offsets and not (offsets_sampled and table):
            raise ValueError("eta_offsets needs offsets_sampled=True and a prior table with 'eta0' and 'd'")
        if fit_nu:
            rows = rows + [("nu", np.nan, np.nan, *NU_RANGE, "LogUniform Student-t degrees of freedom")]
        if beta_R:
            rows = rows + [(f"beta_{c}_{beta_R}", 0.0, BETA_SIGMA, -np.inf, np.inf, f"Normal: dR_{c}/d{beta_R}") for c in beta_R_comps]
        rows = rows + [(f"beta_eta_{v}", 0.0, BETA_SIGMA, -np.inf, np.inf, f"Normal: d eta/d{v}") for v in beta_eta]
        if sigma_R:
            rows = rows + [("sigma_R", 0.0, SIGMA_R_SCALE, 0.0, np.inf, "half-Normal responsivity scatter")]
        if eta_offsets:
            rows = rows + [("eta0", np.nan, np.nan, -np.inf, np.inf, "constant continuum slope")]
        self.eta_offsets, self.beta_R_comps = eta_offsets, tuple(beta_R_comps)
        kinds = {}
        if table is not None:   # name or family ("s", "c", "beta_eta") -> (kind, center, width, lower, upper, source)
            new = []
            for n, *_ in rows:
                fam = (n if n in table else "d" if n.startswith("c_") and eta_offsets else
                       n.rsplit("_", 1)[0] if n.startswith("beta_") else n[0])
                kinds[n], c, w, lo, hi, src = table[fam]
                new.append((n, c, w * width_scale, lo, hi, src))
            rows = new
        elif width_scale != 1.0:
            raise ValueError("width_scale needs a prior table")
        self.kinds = kinds
        self.beta_R, self.beta_eta, self.sigma_R = beta_R, tuple(beta_eta), sigma_R
        self.rows = rows
        self.names = [r[0] for r in rows]
        self.ndim = len(rows)
        self.n_R = 6
        self.amounts, self.scatter, self.scatter_r = amounts, scatter, scatter_r
        self.offsets_sampled, self.fit_nu = offsets_sampled, fit_nu
        self.n_model = 6 + (2 if amounts else 0)
        self._fast, self._unit = None, np.array([r[0].startswith("R_") for r in rows])
        self.dists = []
        for n, c, s, lo, hi, _ in rows:
            if kinds:
                self.dists.append({"truncated normal": lambda: stats.truncnorm((lo - c) / s, (hi - c) / s, loc=c, scale=s),
                                   "normal": lambda: stats.norm(c, s), "half-normal": lambda: stats.halfnorm(scale=s)}[kinds[n]]())
            elif n.startswith("R_"):
                self.dists.append(stats.truncnorm((lo - c) / s, (hi - c) / s, loc=c, scale=s))
            elif n.startswith("a_"):
                self.dists.append(stats.lognorm(s=s, scale=c))
            elif n == "sigma_R":
                self.dists.append(stats.halfnorm(scale=s))
            elif n.startswith("s_") or n == "nu":
                self.dists.append(stats.loguniform(lo, hi))
            else:
                self.dists.append(stats.norm(loc=c, scale=s))

    def kind(self, i):
        if self.kinds:
            return self.kinds[self.names[i]]
        if self.names[i] == "sigma_R":
            return "half-normal"
        return {"b": "normal", "R": "truncated normal", "a": "log-normal (sigma in ln)", "s": "log-uniform",
                "c": "normal", "n": "log-uniform"}[self.names[i][0]]

    def transform(self, u):
        """Inverse CDFs, written out for speed (scipy's frozen ppf costs ~0.1 ms per parameter)."""
        u = np.asarray(u, float)
        f = self._fast
        if f is None:
            lo, d, c, w, L = [np.zeros(self.ndim) for _ in range(5)]
            for i, di in enumerate(self.dists):
                nm, a = di.dist.name, di.kwds
                if nm == "truncnorm":
                    lo[i], d[i] = ndtr(di.args[0]), ndtr(di.args[1]) - ndtr(di.args[0]); c[i], w[i] = a["loc"], a["scale"]
                elif nm == "norm":
                    d[i] = 1.0; c[i], w[i] = di.mean(), di.std()
                elif nm == "halfnorm":
                    lo[i], d[i], w[i] = 0.5, 0.5, a["scale"]
                elif nm == "lognorm":
                    d[i] = 1.0; w[i] = a["s"]; c[i] = np.log(a["scale"]); L[i] = 1
                else:   # loguniform
                    L[i] = 2; c[i], w[i] = np.log(di.args[0]), np.log(di.args[1] / di.args[0])
            f = self._fast = (lo, d, c, w, L)
        lo, d, c, w, L = f
        x = c + w * np.where(L == 2, u, ndtri(np.clip(lo + u * d, 0.0, 1.0)))
        x = np.where(L > 0, np.exp(np.where(L > 0, x, 0.0)), x)
        return np.where(self._unit, np.clip(x, 0.0, 1.0), x)

    def pdf(self, i, x):
        return self.dists[i].pdf(x)

    def split(self, x):
        """x -> Params."""
        x = np.asarray(x, float)
        if x.shape != (self.ndim,):
            raise ValueError(f"parameter vector has shape {x.shape}, the prior has {self.ndim} parameters: {self.names}")
        k = self.n_model
        s = s_r = c = nu = None
        if self.scatter:
            s = x[k:k + 3]; k += 3
        if self.scatter_r:
            s_r = float(x[k]); k += 1
        if self.offsets_sampled:
            c = x[k:k + 3]; k += 3
        if self.fit_nu:
            nu = float(x[k]); k += 1
        bR = None
        if self.beta_R:
            m = len(self.beta_R_comps)
            bR = (self.beta_R, dict(zip(self.beta_R_comps, map(float, x[k:k + m])))); k += m
        be = tuple((v, float(x[k + j])) for j, v in enumerate(self.beta_eta))
        k += len(be)
        sR = None
        if self.sigma_R:
            sR = float(x[k]); k += 1
        if self.eta_offsets:
            be = be + (("const", float(x[k])),)
        return Params(x[:self.n_model], s, s_r, c, nu, bR, be, sR)

    def table(self):
        import pandas as pd
        return pd.DataFrame([dict(param=n, centre=c, sigma=s, lower=lo, upper=hi, prior=self.kind(i), source=src)
                             for i, (n, c, s, lo, hi, src) in enumerate(self.rows)])


# ------------------------------------------------------------------------------------------------ model
@dataclass
class DilutionData:
    """Everything the likelihood needs, as plain arrays.

    cont[band]: (nq,) continuum share; NaN where the quasar has no model in that band (K is then NaN).
    shares[band]: (8, nq) component shares in COMPS order, NaN already set to 0.
    bin_band: (nbins,) band of each bin (u, g or i); bin_idx: list of quasar index arrays per bin;
    y, e: binned data median and its error per bin."""
    cont: dict
    shares: dict
    bin_band: np.ndarray
    bin_idx: list
    y: np.ndarray
    e: np.ndarray
    floor: float = FLOOR
    offsets: str = "profile"
    _ef: np.ndarray = field(init=False, repr=False)
    _ok: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.bin_band = np.asarray(self.bin_band)
        self.y, self.e = np.asarray(self.y, float), np.asarray(self.e, float)
        self._ef = np.sqrt(self.e ** 2 + self.floor ** 2)
        self._ok = np.isfinite(self.y) & (self.e > 0)
        if self.offsets not in ("profile", "marginal"):
            raise ValueError("offsets must be 'profile' or 'marginal'")

    @classmethod
    def from_tables(cls, z, ratio_finite, P, bins, **kw):
        """z (nq,); ratio_finite[band] (nq,) bool, quasar has a measured band ratio; P[species] = DataFrame
        (quasar x band) of shares incl. f_cont; bins = DataFrame with band, z_lo, z_hi, data_median, data_median_err
        (the binned data of tp_common.load)."""
        z = np.asarray(z, float)
        bands = list(RATIO_BANDS) + [REF_BAND]
        shares = {b: np.vstack([sum(np.nan_to_num(np.asarray(P[s][b], float)) for s in GROUPS[c]) for c in COMPS])
                  for b in bands}
        cont = {b: np.asarray(P["f_cont"][b], float) for b in bands}
        idx = [np.flatnonzero((z >= r.z_lo) & (z < r.z_hi) & np.asarray(ratio_finite[r.band], bool))
               for r in bins.itertuples()]
        return cls(cont, shares, bins.band.to_numpy(), idx, bins.data_median.to_numpy(float),
                   bins.data_median_err.to_numpy(float), **kw)


def unpack(x):
    """x = (R_bc, R_fe, R_mg, R_civ, R_ciii, R_other[, a_fe, a_bc]) -> (R, a) arrays in COMPS order."""
    x = np.asarray(x, float)
    if x.shape not in ((6,), (8,)):
        raise ValueError(f"model vector must hold 6 R values, or 6 R values and a_fe, a_bc; got shape {x.shape} "
                         "(scatters, offsets and nu are passed through a Prior)")
    R = np.zeros(len(COMPS)); R[2:] = x[:6]
    a = np.ones(len(COMPS))
    if x.size > 6:
        a[COMPS.index("fe")], a[COMPS.index("bc")] = x[6], x[7]
    return R, a


def K_bands(data: DilutionData, x):
    R, a = unpack(x)
    return {b: np.clip(data.cont[b] - (a - 1) @ S, 0, None) + (R * a) @ S for b, S in data.shares.items()}


def binned_dilution(data: DilutionData, K, need=3):
    with np.errstate(all="ignore"):
        pq = {b: np.log10(K[b] / K[REF_BAND]) for b in RATIO_BANDS}
    out = np.full(len(data.bin_band), np.nan)
    for i, (b, idx) in enumerate(zip(data.bin_band, data.bin_idx)):
        v = pq[b][idx]; v = v[np.isfinite(v)]
        if v.size >= need:
            out[i] = np.median(v)
    return out


def chi2_shape(data: DilutionData, dil):
    """Shape chi2 with one profiled offset per panel. Returns dict(chi2, n, chi2nu, offsets, marg_const, model)."""
    m = data._ok & np.isfinite(dil)
    c, n, marg, offs = 0.0, 0, 0.0, {}
    model = np.full(len(dil), np.nan)
    for b in RATIO_BANDS:
        s = m & (data.bin_band == b)
        if s.any():
            w = 1.0 / data._ef[s] ** 2; d = data.y[s] - dil[s]
            o = float(np.sum(w * d) / w.sum()); offs[b] = o
            c += float(np.sum(w * (d - o) ** 2)); n += int(s.sum())
            marg += 0.5 * np.log(2 * np.pi / w.sum())
            model[data.bin_band == b] = dil[data.bin_band == b] + o
    return dict(chi2=c, n=n, chi2nu=c / (n - 3) if n > 3 else np.nan, offsets=offs, marg_const=marg, model=model)


def chi2_of(data: DilutionData, x):
    return chi2_shape(data, binned_dilution(data, K_bands(data, x)))


def loglike_binned(data: DilutionData, xm):
    s = chi2_of(data, xm)
    if not np.isfinite(s["chi2"]) or s["n"] < 10:
        return -1e300
    return -0.5 * s["chi2"] + (s["marg_const"] if data.offsets == "marginal" else 0.0)


# ------------------------------------------------------------------------------------------------ per-object mode
def log_amp_error(n_ep, var_obs, noise_var, fbar=None):
    """1-sigma measurement error of a = log10(sqrt(V) / Fbar), V = var_obs - noise_var (the excess variance of the
    amplitude table; Fbar cancels in the error of the log).

    Var(V) from Vaughan et al. 2003 (MNRAS 345, 1271), eq. 11 multiplied by Fbar^4:
        err(V)^2 = 2 noise_var^2 / N + 4 noise_var V / N
    (the scatter of the sample variance due to the measurement noise only, for N epochs; it leaves out the
    "red-noise" scatter of the intrinsic variability between realisations, which is what the free intrinsic
    scatter s_b absorbs). Propagated to the log: err(a) = err(V) / (2 ln 10 V). NaN where V <= 0."""
    n_ep, var_obs, noise_var = (np.asarray(v, float) for v in (n_ep, var_obs, noise_var))
    V = var_obs - noise_var
    with np.errstate(invalid="ignore", divide="ignore"):
        eV = np.sqrt(2 * noise_var ** 2 / n_ep + 4 * noise_var * V / n_ep)
        return np.where(V > 0, eV / (2 * np.log(10) * V), np.nan)


@dataclass
class PerObjectData:
    """Per-quasar likelihood data (see the module docstring for the likelihoods).

    cont, shares: as DilutionData.
    iq: (n,) quasars with at least one used panel; mask: (n, 3) panels u, g, i each of them has;
    y: (n, 3) d_ib = log10(sigma_b / sigma_r) (0 where not used);
    eb2: (n, 3) squared error of the single-band amplitude a_b, WITHOUT the r band; er2: (n,) squared error of a_r.
    Views per panel, for diagnostics: idx[b] quasar indices, d[b] data, e[b] total error sqrt(e_b^2 + e_r^2).
    offset_prior: "normal" (default; Normal(OFFSET_PRIOR), normalized, the prior the Student-t mode samples) or "flat"
    (improper, the old Gaussian treatment; its ln Z is not an evidence and it is refused for student_t)."""
    cont: dict
    shares: dict
    iq: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    eb2: np.ndarray
    er2: np.ndarray
    likelihood: str = "gaussian"     # "gaussian" (default) or "student_t"
    nu: float | None = None          # Student-t only; None = 4
    covariance: str = "shared_r"     # "shared_r" (default) or "independent" (old treatment)
    offset_prior: str = "normal"     # "normal" (default) or "flat"
    covariates: dict = field(default_factory=dict)   # name -> (all quasars,) centered covariate (beta_R, beta_eta)
    lever: np.ndarray | None = None  # (3,) log10(lambda_b / lambda_r) for u, g, i (beta_eta)

    def __post_init__(self):
        for name, allowed in (("likelihood", ("gaussian", "student_t")), ("covariance", ("shared_r", "independent")),
                              ("offset_prior", ("normal", "flat"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        if self.likelihood == "gaussian" and self.nu is not None:
            raise ValueError("nu is not used by the Gaussian likelihood")
        if self.likelihood == "student_t":
            if self.offset_prior == "flat":
                raise ValueError("offset_prior='flat' is not used by the Student-t likelihood (offsets are sampled)")
            self.nu = 4.0 if self.nu is None else float(self.nu)
        if not self.mask.any(axis=0).all():
            raise ValueError("every panel needs at least one quasar")
        self.n = int(self.mask.sum())
        self.n_quasars = len(self.iq)
        self._sh = {b: S[:, self.iq] for b, S in self.shares.items()}
        self._co = {b: c[self.iq] for b, c in self.cont.items()}
        self._cv = {k: np.asarray(v, float)[self.iq] for k, v in self.covariates.items()}
        self._cv["const"] = np.ones(len(self.iq))
        if not all(np.isfinite(v).all() for v in self._cv.values()):
            raise ValueError("covariates must be finite for every used quasar")
        self.idx, self.d, self.e = {}, {}, {}
        for k, b in enumerate(RATIO_BANDS):
            m = self.mask[:, k]
            self.idx[b], self.d[b] = self.iq[m], self.y[m, k]
            self.e[b] = np.sqrt(self.eb2[m, k] + self.er2[m])

    @classmethod
    def from_arrays(cls, z, ratio, band_err, P, panel_masks=None, **kw):
        """ratio[b] (nq,), b in u, g, i: per-quasar log10(sigma_b / sigma_r). band_err[b] (nq,), b in u, g, r, i: error
        of the SINGLE-band log amplitude (not of the ratio: the r-band error is added here). P as
        DilutionData.from_tables. panel_masks[b] (nq,) bool selects the quasars of panel b (e.g. those inside the
        binned mode's bins)."""
        bands = list(RATIO_BANDS) + [REF_BAND]
        if set(band_err) != set(bands):
            raise ValueError(f"band_err needs the single-band errors of exactly {bands}; got {list(band_err)}")
        shares = {b: np.vstack([sum(np.nan_to_num(np.asarray(P[s][b], float)) for s in GROUPS[c]) for c in COMPS])
                  for b in bands}
        cont = {b: np.asarray(P["f_cont"][b], float) for b in bands}
        er = np.asarray(band_err[REF_BAND], float)
        nq = len(z)
        mask, y, eb2 = np.zeros((nq, 3), bool), np.zeros((nq, 3)), np.ones((nq, 3))
        for k, b in enumerate(RATIO_BANDS):
            r, eb = np.asarray(ratio[b], float), np.asarray(band_err[b], float)
            m = np.isfinite(r) & np.isfinite(eb) & (eb > 0) & np.isfinite(er) & (er >= 0)
            m &= np.isfinite(cont[b]) & np.isfinite(cont[REF_BAND])
            if panel_masks is not None:
                m &= np.asarray(panel_masks[b], bool)
            mask[:, k] = m; y[m, k] = r[m]; eb2[m, k] = eb[m] ** 2
        iq = np.flatnonzero(mask.any(axis=1))
        return cls(cont, shares, iq, mask[iq], y[iq], eb2[iq], er[iq] ** 2, **kw)


def _k_and_r(data: PerObjectData, xm, bR=None):
    """K per band over the used quasars, the responsivities used ((8,) or, with bR, (8, n)) and the amounts."""
    R, a = unpack(xm)
    if bR is not None:
        R = np.repeat(R[:, None], len(data.iq), axis=1)
        for c, beta in bR[1].items():
            R[COMPS.index(c)] = np.clip(R[COMPS.index(c)] + beta * data._cv[bR[0]], 0.0, 1.0)
        Ra = R * a[:, None]
        K = {b: np.clip(data._co[b] - (a - 1) @ S, 0, None) + np.einsum("cn,cn->n", Ra, S) for b, S in data._sh.items()}
    else:
        K = {b: np.clip(data._co[b] - (a - 1) @ S, 0, None) + (R * a) @ S for b, S in data._sh.items()}
    return K, R, a


def _model_matrix(data: PerObjectData, xm, bR=None, beta_eta=(), K=None):
    """(n, 3) log10(K_b / K_r) + eta term, without offsets; non-finite only where K <= 0 (or where a panel is not used)."""
    K = _k_and_r(data, xm, bR)[0] if K is None else K
    with np.errstate(all="ignore"):
        m = np.column_stack([np.log10(K[b] / K[REF_BAND]) for b in RATIO_BANDS])
    for v, beta in beta_eta:
        m = m + beta * data._cv[v][:, None] * data.lever
    return m


def responsivity_jacobian(data: PerObjectData, xm, K):
    """(6, n, 3) d log10(K_b / K_r) / d R_c for the six free components (0 in unused panels)."""
    a = unpack(xm)[1][2:, None]
    with np.errstate(all="ignore"):
        Jr = a * data._sh[REF_BAND][2:] / K[REF_BAND]
        J = np.stack([a * data._sh[b][2:] / K[b] - Jr for b in RATIO_BANDS], axis=-1) / np.log(10)
    return np.where(data.mask, J, 0.0)


def per_object_model(data: PerObjectData, xm):
    """log10(K_b / K_r) per used quasar and panel (no offsets)."""
    M = _model_matrix(data, xm)
    return {b: M[data.mask[:, k], k] for k, b in enumerate(RATIO_BANDS)}


def covariance_parts(data: PerObjectData, s=None, s_r=None):
    """Per-quasar covariance as C_i = diag(D_i) + g_i * ones (used panels only): D (n, 3), g (n,)."""
    s2 = 0.0 if s is None else np.asarray(s, float) ** 2
    if data.covariance == "independent":
        if s_r is not None:
            raise ValueError("s_r (shared r-band scatter) is not used with covariance='independent'")
        return data.eb2 + data.er2[:, None] + s2, np.zeros(len(data.iq))
    return data.eb2 + s2, data.er2 + (0.0 if s_r is None else s_r ** 2)


class _GlsFull:
    """As _Gls for C_i = diag(D_i) + g_i ones + sigma_R^2 sum_c J_c J_c^T: explicit 3 x 3 inverses (unused panels -> unit
    diagonal, so they do not contribute)."""

    def __init__(self, data, D, g, J, sigma_R):
        m = data.mask
        A = sigma_R ** 2 * np.einsum("cnb,cnd->nbd", J, J) + g[:, None, None]
        A *= m[:, :, None] & m[:, None, :]
        k = np.arange(3)
        A[:, k, k] += np.where(m, D, 1.0)
        (a, b, c), (d, e), f = (A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]), (A[:, 1, 1], A[:, 1, 2]), A[:, 2, 2]
        co = (d * f - e * e, c * e - b * f, b * e - c * d, a * f - c * c, b * c - a * e, a * d - b * b)
        det = a * co[0] + b * co[1] + c * co[2]
        I = np.empty_like(A)
        for (p, q), v in zip(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)), co):
            I[:, p, q] = I[:, q, p] = v / det
        self.I = I * (m[:, :, None] & m[:, None, :])
        self.logdet = np.log(det)
        self.diag = A[:, k, k]

    def solve(self, r):
        return np.einsum("nbd,nd->nb", self.I, r)

    def info(self):
        return self.I.sum(axis=0)


def _gls(data, xm, K, s, s_r, sigma_R):
    """(solver, total variance of every ratio (n, 3))."""
    D, g = covariance_parts(data, s, s_r)
    if sigma_R is None:
        return _Gls(data, D, g), D + g[:, None]
    if data.covariance == "independent":
        raise ValueError("sigma_R is not used with covariance='independent'")
    G = _GlsFull(data, D, g, responsivity_jacobian(data, xm, K), sigma_R)
    return G, G.diag


class _Gls:
    """Inverse and determinant of every C_i (Sherman-Morrison, restricted to the panels the quasar has)."""

    def __init__(self, data, D, g):
        self.W = data.mask / D
        den = 1.0 + g * self.W.sum(axis=1)
        self.h = g / den
        self.logdet = np.where(data.mask, np.log(D), 0.0).sum(axis=1) + np.log(den)

    def solve(self, r):  # C_i^-1 r_i, zero in unused panels
        Wr = self.W * r
        return Wr - self.W * (self.h * Wr.sum(axis=1))[:, None]

    def info(self):      # sum_i C_i^-1 (3 x 3): Fisher matrix of the panel offsets
        return np.diag(self.W.sum(axis=0)) - (self.W * self.h[:, None]).T @ self.W


def per_object_stats(data: PerObjectData, xm, s=None, c=None, s_r=None, bR=None, beta_eta=(), sigma_R=None):
    """chi2 = sum_i r_i^T C_i^-1 r_i (offsets at their GLS best values unless c given), n ratios, offsets, and the
    residuals of each panel normalized by their own total sigma, sqrt(C_i,bb)."""
    K = _k_and_r(data, xm, bR)[0]
    G, var = _gls(data, xm, K, s, s_r, sigma_R)
    with np.errstate(invalid="ignore"):
        r = np.where(data.mask, data.y - _model_matrix(data, xm, bR, beta_eta, K), 0.0)
    bad = ~np.isfinite(r)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} used ratios have a non-finite model")
    o = np.linalg.solve(G.info(), G.solve(r).sum(axis=0)) if c is None else np.asarray(c, float)
    r = np.where(data.mask, r - o, 0.0)
    sd = np.sqrt(var)
    return dict(chi2=float(np.sum(r * G.solve(r))), n=data.n, offsets=dict(zip(RATIO_BANDS, map(float, o))),
                zres={b: (r / sd)[data.mask[:, k], k] for k, b in enumerate(RATIO_BANDS)})


def loglike_per_object(data: PerObjectData, xm, s=None, c=None, nu=None, s_r=None, bR=None, beta_eta=(), sigma_R=None):
    """ln p(all ratios | parameters). Gaussian: offsets integrated over their prior. Student-t: given offsets c."""
    gauss = data.likelihood == "gaussian"
    if gauss and (c is not None or nu is not None):
        raise ValueError("offsets c and nu are not used by the Gaussian likelihood (offsets are marginalized)")
    if not gauss and c is None:
        raise ValueError("Student-t mode needs sampled offsets (Prior(offsets_sampled=True))")
    K = _k_and_r(data, xm, bR)[0]
    with np.errstate(invalid="ignore"):
        r = np.where(data.mask, data.y - _model_matrix(data, xm, bR, beta_eta, K) - (OFFSET_PRIOR[0] if gauss else c), 0.0)
    if not np.all(np.isfinite(r)):
        return -1e300
    G, var = _gls(data, xm, K, s, s_r, sigma_R)
    if not gauss:
        nu = data.nu if nu is None else nu
        if data.covariance == "independent":
            m = data.mask
            return float(np.sum(stats.t.logpdf(r[m], nu, scale=np.sqrt(var[m]))))
        q, p = np.sum(r * G.solve(r), axis=1), data.mask.sum(axis=1)
        return float(np.sum(gammaln(0.5 * (nu + p)) - gammaln(0.5 * nu) - 0.5 * p * np.log(nu * np.pi)
                            - 0.5 * G.logdet - 0.5 * (nu + p) * np.log1p(q / nu)))
    Cr = G.solve(r)
    b, A = Cr.sum(axis=0), G.info()
    ll = -0.5 * np.sum(r * Cr) - 0.5 * G.logdet.sum() - 0.5 * data.n * np.log(2 * np.pi)
    if data.offset_prior == "normal":   # int dc N(c; mean, tau^2 I) prod_i N(r_i; c, C_i)
        A = A + np.eye(3) / OFFSET_PRIOR[1] ** 2
        ll -= 3 * np.log(OFFSET_PRIOR[1])
    else:                               # int dc prod_i N(r_i; c, C_i), improper flat prior of density 1
        ll += 1.5 * np.log(2 * np.pi)
    return float(ll + 0.5 * b @ np.linalg.solve(A, b) - 0.5 * np.linalg.slogdet(A)[1])


def check_compatible(data, prior: Prior):
    """Raise if the prior has a parameter that this likelihood would ignore, or lacks one it needs."""
    bad = []
    if isinstance(data, DilutionData):
        bad = [n for n, on in (("scatter", prior.scatter), ("scatter_r", prior.scatter_r),
                               ("offsets_sampled", prior.offsets_sampled), ("fit_nu", prior.fit_nu),
                               ("beta_R", prior.beta_R), ("beta_eta", prior.beta_eta), ("eta_offsets", prior.eta_offsets), ("sigma_R", prior.sigma_R)) if on]
        what = "the binned-median likelihood"
    else:
        what = f"likelihood='{data.likelihood}', covariance='{data.covariance}'"
        if data.likelihood == "gaussian":
            bad += [n for n, on in (("offsets_sampled", prior.offsets_sampled), ("fit_nu", prior.fit_nu)) if on]
        elif not prior.offsets_sampled:
            raise ValueError("Student-t mode needs sampled offsets (Prior(offsets_sampled=True))")
        if data.covariance == "independent" and prior.scatter_r:
            bad.append("scatter_r")
        if data.covariance == "independent" and prior.sigma_R:
            bad.append("sigma_R")
        need = set(prior.beta_eta) | ({prior.beta_R} if prior.beta_R else set())
        if not need <= set(data.covariates):
            raise ValueError(f"beta_R / beta_eta need covariates {sorted(need)}; the data has {sorted(data.covariates)}")
        if (prior.beta_eta or prior.eta_offsets) and data.lever is None:
            raise ValueError("beta_eta needs the data's lever")
    if bad:
        raise ValueError(f"unused parameters: Prior option(s) {', '.join(bad)} have no effect with {what}")


def lnz_key(data):
    """Name under which the sampler's ln Z may be reported: 'logz' only if it is an evidence."""
    if isinstance(data, DilutionData):
        return "profile_lnz_not_evidence" if data.offsets == "profile" else "flat_offset_lnz_not_evidence"
    return "flat_offset_lnz_not_evidence" if data.offset_prior == "flat" else "logz"


def loglike(data, x, prior: Prior | None = None):
    """Dispatch: DilutionData -> binned-median campaign score; PerObjectData -> per-quasar likelihood."""
    if prior is None:
        q = Params(np.asarray(x, float))
    else:
        check_compatible(data, prior)
        q = prior.split(x)
    if isinstance(data, DilutionData):
        return loglike_binned(data, q.model)
    return loglike_per_object(data, q.model, q.s, q.c, q.nu, q.s_r, q.bR, q.beta_eta, q.sigma_R)


# ------------------------------------------------------------------------------------------------ sampler
_DATA = None
_PRIOR: Prior | None = None


def _ll(x):  # module-level so a fork pool pickles it by reference; reads the globals inherited at fork
    return loglike(_DATA, x, _PRIOR)


def _pt(u):
    return _PRIOR.transform(u)


def time_loglike(data, prior: Prior, n=200, seed=0):
    rng = np.random.default_rng(seed)
    xs = [prior.transform(rng.uniform(size=prior.ndim)) for _ in range(n)]
    t = time.perf_counter()
    for x in xs:
        loglike(data, x, prior)
    return (time.perf_counter() - t) / n


def run_nested(data, prior: Prior, nlive=500, dlogz=0.1, sample="rwalk", procs=4, seed=20261201,
               print_progress=True, **sampler_kw):
    """Static dynesty NestedSampler; a fork multiprocessing pool of `procs` processes (1 = no pool).
    Binned mode: sample='rwalk' (rugged, step-like likelihood). Per-object mode: smooth, sample='auto' is fine."""
    import dynesty
    from multiprocessing import get_context
    check_compatible(data, prior)
    global _DATA, _PRIOR
    _DATA, _PRIOR = data, prior
    rstate = np.random.default_rng(seed)
    kw = dict(nlive=nlive, sample=sample, rstate=rstate, **sampler_kw)
    if procs > 1:
        with get_context("fork").Pool(procs) as pool:
            s = dynesty.NestedSampler(_ll, _pt, prior.ndim, pool=pool, queue_size=procs, **kw)
            s.run_nested(dlogz=dlogz, print_progress=print_progress)
    else:
        s = dynesty.NestedSampler(_ll, _pt, prior.ndim, **kw)
        s.run_nested(dlogz=dlogz, print_progress=print_progress)
    return s.results


def summarize(results, data, prior: Prior):
    """Posterior median and 16/84 %, ln Z (under the name lnz_key(data): 'logz' only if it is an evidence), the max-likelihood sample and its chi2 (binned: shape chi2;
    per-object: chi2 with the sample's covariance, offsets at their best values, and normalized-residual SD; the
    expected chi2_nu of a Student-t fit is nu / (nu - 2), not 1)."""
    from dynesty import utils as dyfunc
    w = results.importance_weights()
    samp = results.samples
    key = lnz_key(data)
    out = dict({key: float(results.logz[-1]), key + "_err": float(results.logzerr[-1])}, niter=int(results.niter),
               ncall=int(np.sum(results.ncall)), eff=float(results.eff), ndim=prior.ndim)
    for i, n in enumerate(prior.names):
        q = dyfunc.quantile(samp[:, i], [0.16, 0.5, 0.84], weights=w)
        c, sg = prior.rows[i][1], prior.rows[i][2]
        if n.startswith("R_"):
            shift = (q[1] - c) / sg
        elif n.startswith("beta_") or n == "eta0":
            shift = (q[1] - c) / sg
        elif n.startswith("a_"):
            shift = np.log(q[1] / c) / sg
        else:
            shift = np.nan
        out.update({f"{n}_p16": q[0], f"{n}_med": q[1], f"{n}_p84": q[2], f"{n}_shift_prior_sigma": shift})
    j = int(np.argmax(results.logl))
    xml = samp[j]
    q_ = prior.split(xml)
    out.update(maxl_logl=float(results.logl[j]), **{f"maxl_{n}": v for n, v in zip(prior.names, xml)})
    if isinstance(data, DilutionData):
        st = chi2_of(data, q_.model)
        out.update(maxl_chi2=st["chi2"], maxl_nbins=st["n"], maxl_chi2nu=st["chi2nu"],
                   maxl_chi2nu_minus_npar=st["chi2"] / (st["n"] - 3 - prior.ndim))
    else:
        st = per_object_stats(data, q_.model, q_.s, q_.c, q_.s_r, q_.bR, q_.beta_eta, q_.sigma_R)
        dof = st["n"] - 3 - prior.ndim + (3 if prior.offsets_sampled else 0) + (1 if prior.fit_nu else 0)
        za = np.concatenate([st["zres"][b] for b in RATIO_BANDS])
        nu = None if data.likelihood == "gaussian" else (data.nu if q_.nu is None else q_.nu)
        out.update(maxl_chi2=st["chi2"], maxl_nbins=st["n"], maxl_chi2nu=st["chi2"] / dof,
                   chi2nu_expected=1.0 if nu is None else (nu / (nu - 2) if nu > 2 else np.inf),
                   maxl_n_absz_gt4=int(np.sum(np.abs(za) > 4)), maxl_n_absz_gt3=int(np.sum(np.abs(za) > 3)),
                   **{f"maxl_zres_sd_{b}": float(np.std(st["zres"][b])) for b in RATIO_BANDS},
                   **{f"maxl_zres_mad_sd_{b}": float(1.4826 * np.median(np.abs(st["zres"][b] - np.median(st["zres"][b]))))
                      for b in RATIO_BANDS})
    return out


# ------------------------------------------------------------------------------------------------ plot
def corner_plot(results, prior: Prior, path, points=None, style=None, label_map=None):
    """Corner plot of the equal-weight posterior; diagonal panels show the prior density as a dashed curve.
    points: list of (label, colour, values aligned to prior.names, NaN to skip) drawn as lines/markers."""
    import matplotlib.pyplot as plt
    import corner
    if style:
        plt.style.use(style)
    se = results.samples_equal(rstate=np.random.default_rng(0))
    labels = [(label_map or {}).get(n, n) for n in prior.names]
    rng_ = []
    pv = np.array([np.asarray(v, float) for _, _, v in (points or [])]).reshape(-1, prior.ndim)
    for i, n in enumerate(prior.names):
        lo, hi = np.percentile(se[:, i], [0.1, 99.9])
        if pv.size and np.isfinite(pv[:, i]).any():   # keep the reference points inside the panels
            lo, hi = min(lo, np.nanmin(pv[:, i])), max(hi, np.nanmax(pv[:, i]))
        pad = 0.1 * (hi - lo) + 1e-3
        if n.startswith("R_"):
            rng_.append((max(0.0, lo - pad), min(1.0, hi + pad)))
        else:
            rng_.append((lo - pad if n.startswith(("c_", "beta_")) else max(0.0, lo - pad), hi + pad))
    nd = prior.ndim
    fig = plt.figure(figsize=(1.25 * nd + 0.6, 1.25 * nd + 0.6))
    corner.corner(se, fig=fig, labels=labels, range=rng_, bins=30, smooth=1.0, color="0.25",
                  hist_kwargs=dict(density=True), plot_datapoints=False, levels=(0.393, 0.865),
                  label_kwargs=dict(fontsize=9), max_n_ticks=3)
    axes = np.array(fig.axes).reshape(nd, nd)
    handles = []
    for i in range(nd):
        ax = axes[i, i]
        g = np.linspace(*rng_[i], 300)
        h, = ax.plot(g, prior.pdf(i, g), color="#0072B2", ls="--", lw=1.1)
        ax.set_ylim(0, None)
        ax.relim(); ax.autoscale_view(scalex=False)
    handles.append((h, "prior"))
    for lab, col, vals in (points or []):
        vals = np.asarray(vals, float)
        for i in range(nd):
            if np.isfinite(vals[i]):
                axes[i, i].axvline(vals[i], color=col, lw=1.1)
            for j in range(i):
                if np.isfinite(vals[i]) and np.isfinite(vals[j]):
                    axes[i, j].plot(vals[j], vals[i], "s", color=col, ms=3.5)
                    axes[i, j].axvline(vals[j], color=col, lw=0.7); axes[i, j].axhline(vals[i], color=col, lw=0.7)
        handles.append((plt.Line2D([], [], color=col, lw=2.0), lab))
    handles.insert(0, (plt.Line2D([], [], color="0.25", lw=2.0), "posterior"))
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="upper right", frameon=False,
               bbox_to_anchor=(0.97, 0.97), fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def corner_overlay(sets, prior: Prior, path, points=None, style=None, label_map=None):
    """Overlay of several posteriors on the parameters of `prior` (e.g. Prior() for the six R): each set is
    (results, label, colour) whose first prior.ndim columns are those parameters. Prior density dashed on the
    diagonal; points as in corner_plot."""
    import matplotlib.pyplot as plt
    import corner
    if style:
        plt.style.use(style)
    nd = prior.ndim
    eq = [(r.samples_equal(rstate=np.random.default_rng(0))[:, :nd], lab, col) for r, lab, col in sets]
    allx = np.vstack([e for e, _, _ in eq])
    rng_ = []
    pv = np.array([np.asarray(v, float)[:nd] for _, _, v in (points or [])]).reshape(-1, nd)
    for i in range(nd):
        lo, hi = np.percentile(allx[:, i], [0.1, 99.9])
        if pv.size:
            lo, hi = min(lo, np.nanmin(pv[:, i])), max(hi, np.nanmax(pv[:, i]))
        pad = 0.1 * (hi - lo) + 1e-3
        rng_.append((max(0.0, lo - pad), min(1.0, hi + pad)))
    fig = plt.figure(figsize=(1.25 * nd + 0.6, 1.25 * nd + 0.6))
    for e, lab, col in eq:
        corner.corner(e, fig=fig, range=rng_, bins=30, smooth=1.0, color=col, hist_kwargs=dict(density=True, color=col),
                      plot_datapoints=False, plot_density=False, levels=(0.393, 0.865),
                      labels=[(label_map or {}).get(n, n) for n in prior.names], label_kwargs=dict(fontsize=9),
                      max_n_ticks=3)
    axes = np.array(fig.axes).reshape(nd, nd)
    for i in range(nd):
        g = np.linspace(*rng_[i], 300)
        axes[i, i].plot(g, prior.pdf(i, g), color="0.5", ls="--", lw=1.0)
        axes[i, i].set_ylim(0, None); axes[i, i].autoscale(axis="y")
        axes[i, i].set_ylim(0, None)
    handles = [(plt.Line2D([], [], color=col, lw=2.0), lab) for _, lab, col in eq]
    handles.append((plt.Line2D([], [], color="0.5", ls="--", lw=1.0), "prior"))
    for lab, col, vals in (points or []):
        vals = np.asarray(vals, float)
        for i in range(nd):
            axes[i, i].axvline(vals[i], color=col, lw=1.0)
            for j in range(i):
                axes[i, j].plot(vals[j], vals[i], "s", color=col, ms=3.5)
        handles.append((plt.Line2D([], [], color=col, lw=2.0), lab))
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="upper right", frameon=False,
               bbox_to_anchor=(0.97, 0.97), fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path
