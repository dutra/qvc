"""qvc.hubble.responsivity_nested: prior transform; binned chi2 equal to the campaign score (tp_common.bin_median +
tp_common.score, re-stated below as the reference); per-quasar likelihoods against scipy, brute-force offset integrals
and mocks with a shared r-band error; refusal of unused parameters."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qvc.hubble import responsivity_nested as rn

BANDS = ("u", "g", "r", "i")
SPECIES = ["f_host", "f_narrow", "f_bc", "f_feii_uv", "f_feii_opt", "f_MgII", "f_CIV", "f_CIII", "f_Lya",
           "f_otherUV", "f_Balmer"]


def test_prior_transform():
    p = rn.Prior(amounts=True)
    assert p.names == ["R_bc", "R_fe", "R_mg", "R_civ", "R_ciii", "R_other", "a_fe", "a_bc"]
    rng = np.random.default_rng(1)
    x = np.array([p.transform(u) for u in rng.uniform(size=(2000, p.ndim))])
    assert np.all((x[:, :6] >= 0) & (x[:, :6] <= 1)) and np.all(x[:, 6:] > 0)
    # truncated normal: CDF of the mapped value returns u
    for i, (n, c, s, lo, hi, _) in enumerate(p.rows[:6]):
        for u in (0.05, 0.5, 0.95):
            v = p.transform(np.full(p.ndim, u))[i]
            assert stats.norm.cdf(v, c, s) - stats.norm.cdf(lo, c, s) == pytest.approx(
                u * (stats.norm.cdf(hi, c, s) - stats.norm.cdf(lo, c, s)), abs=1e-9)
    # log-normal amounts: median 1, +1 sigma = x2
    assert p.transform(np.full(p.ndim, 0.5))[6] == pytest.approx(1.0)
    assert p.transform(np.full(p.ndim, stats.norm.cdf(1.0)))[7] == pytest.approx(2.0)
    # untruncated limit: a wide interval leaves the R_mg median at the centre
    assert p.transform(np.full(p.ndim, 0.5))[2] == pytest.approx(0.45, abs=0.01)


def _reference_chi2(z, rfin, P, bins, R, a, floor=0.01):
    """tp_common.bin_median + tp_common.score (shape part) with the tuner K of tune_R_fe_bc_amounts.K_tuner."""
    groups = rn.GROUPS
    K = {}
    for b in BANDS:
        sh = {c: sum(np.nan_to_num(P[s][b].to_numpy(float)) for s in groups[c]) for c in rn.COMPS}
        extra = sum((a[c] - 1) * sh[c] for c in rn.COMPS)
        K[b] = np.clip(P["f_cont"][b].to_numpy(float) - extra, 0, None) + sum(R[c] * a[c] * sh[c] for c in rn.COMPS)
    pq = {b: np.log10(K[b] / K["r"]) for b in ("u", "g", "i")}
    dil = np.full(len(bins), np.nan)
    for i, r in enumerate(bins.itertuples()):
        m = (z >= r.z_lo) & (z < r.z_hi) & rfin[r.band]
        v = pq[r.band][m]; v = v[np.isfinite(v)]
        if v.size >= 3:
            dil[i] = np.median(v)
    y, e, bands = bins.data_median.to_numpy(), bins.data_median_err.to_numpy(), bins.band.to_numpy()
    m = np.isfinite(dil) & np.isfinite(y) & (e > 0)
    ef = np.sqrt(e ** 2 + floor ** 2)
    c = 0.0
    for b in ("u", "g", "i"):
        s = m & (bands == b)
        w = 1 / ef[s] ** 2; o = np.sum(w * (y[s] - dil[s])) / w.sum()
        c += np.sum(((y[s] - dil[s] - o) / ef[s]) ** 2)
    return c, int(m.sum())


@pytest.mark.parametrize("amounts", [False, True])
def test_chi2_matches_reference(amounts):
    rng = np.random.default_rng(7)
    nq = 120
    z = rng.uniform(0.3, 2.5, nq)
    P = {}
    for s in SPECIES:
        P[s] = pd.DataFrame(rng.uniform(0, 0.08, (nq, 4)), columns=BANDS)
    tot = sum(P[s] for s in SPECIES)
    P["f_cont"] = 1 - tot
    P["f_cont"].iloc[:5, 0] = np.nan  # a few quasars with no u-band model
    P["f_CIV"].iloc[5:9, 1] = np.nan
    rfin = {b: rng.uniform(size=nq) > 0.1 for b in ("u", "g", "i")}
    edges = np.linspace(0.3, 2.5, 7)
    bins = pd.DataFrame([dict(band=b, z_lo=lo, z_hi=hi, data_median=rng.normal(0.1, 0.05), data_median_err=rng.uniform(0.005, 0.03))
                         for b in ("u", "g", "i") for lo, hi in zip(edges[:-1], edges[1:])])
    x = np.array([0.9, 0.2, 0.5, 0.4, 0.35, 0.5] + ([2.5, 0.7] if amounts else []))
    data = rn.DilutionData.from_tables(z, rfin, P, bins)
    got = rn.chi2_of(data, x)
    R = dict(host=0.0, narrow=0.0, **dict(zip(rn.R_NAMES, x[:6])))
    a = dict.fromkeys(rn.COMPS, 1.0)
    if amounts:
        a["fe"], a["bc"] = x[6], x[7]
    ref, n = _reference_chi2(z, rfin, P, bins, R, a)
    assert got["n"] == n
    assert got["chi2"] == pytest.approx(ref, rel=1e-12)
    assert rn.loglike(data, x) == pytest.approx(-0.5 * ref, rel=1e-12)
    # marginalised offsets: same chi2 plus a parameter-independent constant
    dm = rn.DilutionData.from_tables(z, rfin, P, bins, offsets="marginal")
    assert rn.loglike(dm, x) - rn.loglike(data, x) == pytest.approx(got["marg_const"])


def test_log_amp_error():
    # V = 1, noise 0.04, N = 50: err(V)^2 = 2*0.0016/50 + 4*0.04/50
    e = rn.log_amp_error(50, 1.04, 0.04)
    assert e == pytest.approx(np.sqrt(2 * 0.04 ** 2 / 50 + 4 * 0.04 / 50) / (2 * np.log(10)))
    assert np.isnan(rn.log_amp_error(50, 0.03, 0.04))


X0 = np.array([0.9, 0.2, 0.5, 0.4, 0.35, 0.5])
S3 = np.array([0.05, 0.03, 0.02])


def _shares(rng, nq, hi=0.08):
    P = {s: pd.DataFrame(rng.uniform(0, hi, (nq, 4)), columns=BANDS) for s in SPECIES}
    P["f_cont"] = 1 - sum(P[s] for s in SPECIES)
    return P


def _mock(nq, seed=3, x=X0, s=S3, s_r=0.0, off=(0.1, 0.05, -0.04), missing=True, hi=0.08, t_nu=None, **kw):
    """Mock single-band amplitudes with a shared r-band error; returns PerObjectData, its constructor (for other
    likelihoods on the same data), the single-band errors and the mock ratios (NaN where missing)."""
    rng = np.random.default_rng(seed)
    P = _shares(rng, nq, hi)
    err = {b: rng.uniform(0.01, 0.04, nq) for b in "ugi"} | {"r": rng.uniform(0.02, 0.06, nq)}
    d0 = rn.PerObjectData.from_arrays(np.ones(nq), {b: np.zeros(nq) for b in "ugi"}, err, P)
    mod = rn.per_object_model(d0, x)
    w = np.ones(nq) if t_nu is None else np.sqrt(t_nu / rng.chisquare(t_nu, nq))
    xr = rng.normal(size=nq) * np.hypot(err["r"], s_r) * w
    ratio = {b: mod[b] + off[k] + rng.normal(size=nq) * np.hypot(err[b], s[k]) * w - xr for k, b in enumerate("ugi")}
    if missing:
        ratio["u"][: nq // 3] = np.nan
        ratio["i"][nq // 4: nq // 2] = np.nan
        ratio["g"][: nq // 6] = np.nan       # some quasars have i/r only
        for b in "ugi":
            ratio[b][-1] = np.nan            # and one has no ratio at all
    make = lambda **k: rn.PerObjectData.from_arrays(np.ones(nq), ratio, err, P, **k)  # noqa: E731
    return make(**kw), make, err, ratio


def _cov(err, i, m, s, s_r):
    """Full covariance of the panels m of quasar i, written out from the definition."""
    C = np.diag([err[b][i] ** 2 + s[k] ** 2 for k, b in enumerate("ugi")]) + (err["r"][i] ** 2 + s_r ** 2) * np.ones((3, 3))
    return C[np.ix_(m, m)]


def test_missing_panels_bookkeeping():
    g, _, err, ratio = _mock(60)
    assert g.n_quasars == 59 and g.n == sum(np.isfinite(ratio[b]).sum() for b in "ugi")
    assert set(g.mask.sum(1)) == {1, 2, 3}
    # the r error is counted once: diag(C) = e_b^2 + e_r^2 and off-diagonal = e_r^2
    D, gg = rn.covariance_parts(g)
    k = np.flatnonzero(g.mask.all(1))[0]; i = g.iq[k]
    assert np.allclose(np.diag(D[k]) + gg[k], _cov(err, i, [0, 1, 2], (0, 0, 0), 0.0), rtol=1e-12)
    with pytest.raises(ValueError, match="band_err"):  # old call style (error of the ratio, no r band)
        rn.PerObjectData.from_arrays(np.ones(60), ratio, {b: err[b] for b in "ugi"}, _shares(np.random.default_rng(0), 60))


@pytest.mark.parametrize("s_r", [0.0, 0.04])
@pytest.mark.parametrize("lik", ["gaussian", "student_t"])
def test_covariance_likelihood_against_scipy(lik, s_r):
    """Known offsets: multivariate_t directly; Gaussian through the joint density of all ratios, where marginalizing
    c ~ Normal(0, tau^2) adds tau^2 to the covariance of every pair of ratios in the same panel."""
    g, make, err, ratio = _mock(40, s_r=s_r)
    pr = rn.Prior(scatter=True, scatter_r=True, offsets_sampled=lik == "student_t")
    c = np.array([0.1, 0.05, -0.04]); mod = rn._model_matrix(g, X0)
    sr = max(s_r, 1e-3)
    if lik == "student_t":
        t = make(likelihood="student_t", nu=4.0); ref = 0.0
        for k, i in enumerate(t.iq):
            m = np.flatnonzero(t.mask[k])
            ref += stats.multivariate_t.logpdf(t.y[k, m], loc=(mod[k] + c)[m], shape=_cov(err, i, m, S3, sr), df=4.0)
        assert rn.loglike(t, np.r_[X0, S3, sr, c], pr) == pytest.approx(ref, rel=1e-10)
        return
    rows = [(k, b) for k in range(len(g.iq)) for b in range(3) if g.mask[k, b]]
    C = np.zeros((len(rows),) * 2)
    for p, (k, b) in enumerate(rows):
        for q, (l, d) in enumerate(rows):
            C[p, q] = rn.OFFSET_PRIOR[1] ** 2 * (b == d)
            if k == l:
                C[p, q] += _cov(err, g.iq[k], [0, 1, 2], S3, sr)[b, d]
    y = np.array([g.y[k, b] - mod[k, b] for k, b in rows])
    ref = stats.multivariate_normal.logpdf(y, np.zeros(len(y)), C)
    assert rn.loglike(g, np.r_[X0, S3, sr], pr) == pytest.approx(ref, rel=1e-10)


def test_gaussian_marginalization_brute_force():
    """Analytic offset integral against a 3-dimensional grid integral of likelihood x Normal(0, 0.5) prior."""
    g, _, err, _ = _mock(12, missing=True)
    mod = rn._model_matrix(g, X0)
    ax = [np.linspace(-0.2, 0.4, 121), np.linspace(-0.2, 0.3, 121), np.linspace(-0.3, 0.2, 121)]
    cc = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    lg = np.sum(stats.norm.logpdf(cc, *rn.OFFSET_PRIOR), axis=-1)
    for k, i in enumerate(g.iq):
        m = np.flatnonzero(g.mask[k])
        lg = lg + stats.multivariate_normal.logpdf(cc[..., m] + mod[k, m], g.y[k, m], _cov(err, i, m, S3, 0.0)).reshape(lg.shape)
    v = np.exp(lg - lg.max())
    for a in ax[::-1]:
        v = np.trapezoid(v, a, axis=-1)
    assert rn.loglike(g, np.r_[X0, S3], rn.Prior(scatter=True)) == pytest.approx(lg.max() + np.log(v), abs=1e-5)


def test_independent_switch_is_the_old_treatment():
    g, make, err, ratio = _mock(200)
    xs = np.r_[X0, S3]; pr = rn.Prior(scatter=True)
    old = make(covariance="independent", offset_prior="flat"); new = make(covariance="independent")
    mod = rn.per_object_model(g, X0); ref_f = ref_n = 0.0
    cs = np.linspace(-0.5, 0.5, 40001)
    for k, b in enumerate("ugi"):
        i = g.idx[b]; v = err[b][i] ** 2 + err["r"][i] ** 2 + S3[k] ** 2; r = ratio[b][i] - mod[b]
        assert np.allclose(g.e[b], np.hypot(err[b][i], err["r"][i]))
        lg = -0.5 * (np.sum(r ** 2 / v) - 2 * cs * np.sum(r / v) + cs ** 2 * np.sum(1 / v)) - 0.5 * np.sum(np.log(2 * np.pi * v))
        ref_f += lg.max() + np.log(np.trapezoid(np.exp(lg - lg.max()), cs))
        lp = lg + stats.norm.logpdf(cs, *rn.OFFSET_PRIOR)
        ref_n += lp.max() + np.log(np.trapezoid(np.exp(lp - lp.max()), cs))
    assert rn.loglike(old, xs, pr) == pytest.approx(ref_f, abs=1e-5)
    assert rn.loglike(new, xs, pr) == pytest.approx(ref_n, abs=1e-5)
    assert rn.lnz_key(old) == "flat_offset_lnz_not_evidence" and rn.lnz_key(new) == "logz"
    # no r-band error: shared_r and independent are the same Gaussian likelihood
    g.er2[:] = 0; new.er2[:] = 0
    assert rn.loglike(g, xs, pr) == pytest.approx(rn.loglike(new, xs, pr), rel=1e-12)
    # univariate Student-t per ratio, fitted nu
    t = make(likelihood="student_t", covariance="independent")
    c = np.array([0.1, 0.05, -0.04])
    ref = sum(np.sum(stats.t.logpdf(t.d[b] - mod[b] - c[k], 7.0, scale=np.hypot(t.e[b], S3[k]))) for k, b in enumerate("ugi"))
    assert rn.loglike(t, np.r_[xs, c, 7.0], rn.Prior(scatter=True, offsets_sampled=True, fit_nu=True)) == pytest.approx(ref, rel=1e-12)


def test_student_t_large_nu_is_gaussian():
    """Student-t with nu -> infinity times the Normal offset prior, integrated over the offsets by Laplace's method
    (exact for a Gaussian), equals the marginalized Gaussian: same ln Z convention in both likelihoods."""
    g, make, _, _ = _mock(80)
    t = make(likelihood="student_t", nu=1e7)
    xs = np.r_[X0, S3]
    D, gg = rn.covariance_parts(g, S3); G = rn._Gls(g, D, gg)
    A = G.info() + np.eye(3) / rn.OFFSET_PRIOR[1] ** 2
    c = np.linalg.solve(A, G.solve(np.where(g.mask, g.y - rn._model_matrix(g, X0), 0)).sum(0))
    lt = rn.loglike(t, np.r_[xs, c], rn.Prior(scatter=True, offsets_sampled=True))
    ref = lt + stats.norm.logpdf(c, *rn.OFFSET_PRIOR).sum() + 1.5 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(A)[1]
    assert rn.loglike(g, xs, rn.Prior(scatter=True)) == pytest.approx(ref, abs=1e-3)


def test_unused_parameters_raise():
    g, make, _, _ = _mock(30)
    t = make(likelihood="student_t"); ind = make(covariance="independent")
    z = np.linspace(0.3, 2.5, 30); P = _shares(np.random.default_rng(0), 30)
    bins = pd.DataFrame([dict(band=b, z_lo=0.3, z_hi=2.6, data_median=0.1, data_median_err=0.01) for b in "ugi"])
    binned = rn.DilutionData.from_tables(z, {b: np.ones(30, bool) for b in "ugi"}, P, bins)
    for data, kw in [(g, dict(offsets_sampled=True)), (g, dict(fit_nu=True)), (ind, dict(scatter_r=True)),
                     (binned, dict(scatter=True)), (binned, dict(scatter_r=True)), (binned, dict(offsets_sampled=True)),
                     (binned, dict(fit_nu=True))]:
        pr = rn.Prior(**kw)
        with pytest.raises(ValueError, match="unused parameters"):
            rn.loglike(data, pr.transform(np.full(pr.ndim, 0.5)), pr)
        with pytest.raises(ValueError, match="unused parameters"):
            rn.run_nested(data, pr, procs=1)
    with pytest.raises(ValueError, match="sampled offsets"):
        rn.loglike(t, np.r_[X0, S3], rn.Prior(scatter=True))
    with pytest.raises(ValueError, match="not used"):
        rn.loglike_per_object(g, X0, c=np.zeros(3))
    with pytest.raises(ValueError, match="not used"):
        rn.loglike_per_object(ind, X0, s_r=0.1)
    with pytest.raises(ValueError, match="not used"):
        make(nu=4.0)
    with pytest.raises(ValueError, match="not used"):
        make(likelihood="student_t", offset_prior="flat")
    with pytest.raises(ValueError, match="parameter vector"):
        rn.loglike(g, np.r_[X0, S3], rn.Prior())
    with pytest.raises(ValueError, match="model vector"):
        rn.loglike(g, np.r_[X0, S3])


def test_binned_lnz_is_not_called_evidence():
    g, make, _, _ = _mock(30)
    bins = pd.DataFrame([dict(band=b, z_lo=0.3, z_hi=2.6, data_median=0.1, data_median_err=0.01) for b in "ugi"])
    P = _shares(np.random.default_rng(0), 30)
    for o, key in (("profile", "profile_lnz_not_evidence"), ("marginal", "flat_offset_lnz_not_evidence")):
        d = rn.DilutionData.from_tables(np.linspace(0.3, 2.5, 30), {b: np.ones(30, bool) for b in "ugi"}, P, bins, offsets=o)
        assert rn.lnz_key(d) == key


@pytest.mark.parametrize("lik,nu", [("gaussian", None), ("student_t", 4.0)])
@pytest.mark.parametrize("j", [0, 3])
def test_scatter_posterior_is_calibrated(lik, nu, j):
    """s_u (j = 0) or s_r (j = 3) drawn from its log-uniform prior: its rank in the posterior is uniform over mocks."""
    grid = np.geomspace(1e-3, 0.2, 80); rng = np.random.default_rng(j)
    c = None if nu is None else np.array([0.1, 0.05, -0.04])
    rank = []
    for seed in range(150):
        p = np.array([0.02, 0.02, 0.02, 0.04]); p[j] = np.exp(rng.uniform(*np.log(grid[[0, -1]])))
        d = _mock(150, seed=seed, s=p[:3], s_r=p[3], t_nu=nu)[1](likelihood=lik)
        l = np.array([rn.loglike_per_object(d, X0, q[:3], c, None, q[3]) for q in (np.where(np.arange(4) == j, v, p) for v in grid)])
        w = np.exp(l - l.max()); C = np.r_[0, np.cumsum(w[1:] + w[:-1])]
        rank.append(np.interp(np.log(p[j]), np.log(grid), C / C[-1]))
    assert stats.kstest(rank, "uniform").pvalue > 1e-3


@pytest.mark.parametrize("lik", ["gaussian", "student_t"])
def test_recovers_known_R_with_shared_r_error(lik):
    """Mock with a shared r-band error and scatter: the true R, s_b and s_r are within the posterior, and the shared-r
    covariance has a higher ln Z than the independent treatment on the same data. The scatters are 0.05 dex, above the
    measurement errors, so that the data and not the log-uniform prior set them (a pull in posterior half-widths is
    meaningless for an unresolved scatter); test_scatter_posterior_is_calibrated covers small scatters."""
    x = np.array([0.8, 0.3, 0.45, 0.4, 0.5, 0.6])
    g, make, _, _ = _mock(500, seed=11, x=x, s=(0.05, 0.05, 0.05), s_r=0.05, hi=0.16,
                          t_nu=None if lik == "gaussian" else 4.0)
    t = lik == "student_t"
    data = make(likelihood=lik)
    pr = rn.Prior(scatter=True, scatter_r=True, offsets_sampled=t)
    S = rn.summarize(rn.run_nested(data, pr, nlive=150, dlogz=0.5, sample="rwalk", procs=1, seed=5, print_progress=False), data, pr)
    truth = dict(zip([f"R_{c}" for c in rn.R_NAMES], x)) | dict(s_u=0.05, s_g=0.05, s_i=0.05, s_r=0.05)
    pull = {n: (S[n + "_med"] - v) / (0.5 * (S[n + "_p84"] - S[n + "_p16"])) for n, v in truth.items()}
    assert max(map(abs, pull.values())) < 3.0, pull
    assert 0.5 * (S["R_bc_p84"] - S["R_bc_p16"]) < 0.15   # the data, not the prior, set R
    ind = make(likelihood=lik, covariance="independent"); pi = rn.Prior(scatter=True, offsets_sampled=t)
    Si = rn.summarize(rn.run_nested(ind, pi, nlive=150, dlogz=0.5, sample="rwalk", procs=1, seed=5, print_progress=False), ind, pi)
    assert S["logz"] - Si["logz"] > 20


# ------------------------------------------------------------------ covariate slopes and responsivity scatter (all off by default)
TABLE = {f"R_{c}": ("truncated normal", 0.5, 0.2, 0.0, 1.0, "") for c in rn.R_NAMES} | {
    "s": ("half-normal", 0.0, 0.1, 0.0, np.inf, ""), "c": ("normal", 0.0, 0.5, -np.inf, np.inf, ""), "d": ("normal", 0.0, 0.02, -np.inf, np.inf, ""),
    "eta0": ("normal", -0.45, 0.15, -np.inf, np.inf, ""), "sigma_R": ("half-normal", 0.0, 0.2, 0.0, np.inf, ""),
    "beta_eta": ("normal", 0.0, 0.1, -np.inf, np.inf, "")} | {f"beta_{c}": ("normal", -0.1, 0.2, -np.inf, np.inf, "") for c in rn.R_NAMES}
LEVER = np.array([-0.24, -0.12, 0.08])


def _mock_cov(nq=40, **kw):
    x = np.random.default_rng(1).normal(0, 0.4, nq)
    return _mock(nq)[1](likelihood="student_t", covariates={"L": x}, lever=LEVER, **kw)


def test_slopes_and_sigma_R_against_explicit_density():
    """Written out per quasar: R_c(x) with clipping, the eta term, and C_i with the numerical Jacobian of the log ratios."""
    d = _mock_cov()
    pr = rn.Prior(scatter=True, scatter_r=True, offsets_sampled=True, beta_R="L", beta_R_comps=rn.R_NAMES, beta_eta=("L",), sigma_R=True)
    assert pr.names[-8:] == [f"beta_{c}_L" for c in rn.R_NAMES] + ["beta_eta_L", "sigma_R"]
    bet, be, sR, c, sr = np.array([0.3, -0.4, 0.9, -0.9, 0.5, 0.2]), 0.1, 0.15, np.array([0.1, 0.05, -0.04]), 0.02
    ref, clipped = 0.0, 0
    for k, i in enumerate(d.iq):
        m = np.flatnonzero(d.mask[k]); L = d.covariates["L"][i]
        raw = X0 + bet * L; R = np.clip(raw, 0, 1); clipped += np.any(R != raw)

        def lr(R):
            K = {b: d.cont[b][i] + R @ d.shares[b][2:, i] for b in "ugri"}
            return np.array([np.log10(K[b] / K["r"]) for b in "ugi"])
        J = np.array([(lr(R + h) - lr(R - h)) / 2e-5 for h in 1e-5 * np.eye(6)])
        C = np.diag(d.eb2[k] + S3 ** 2) + (d.er2[k] + sr ** 2) + sR ** 2 * J.T @ J
        ref += stats.multivariate_t.logpdf(d.y[k, m], (lr(R) + be * L * LEVER + c)[m], C[np.ix_(m, m)], df=4.0)
    assert clipped > 5
    x = np.r_[X0, S3, sr, c, bet, be, sR]
    assert rn.loglike(d, x, pr) == pytest.approx(ref, rel=1e-8)
    # all new parameters at zero: the baseline likelihood
    assert rn.loglike(d, np.r_[X0, S3, sr, c, np.zeros(7), 1e-12], pr) == pytest.approx(
        rn.loglike(d, np.r_[X0, S3, sr, c], rn.Prior(scatter=True, scatter_r=True, offsets_sampled=True)), rel=1e-10)


def test_eta_offsets_and_prior_table():
    d = _mock_cov()
    p0 = rn.Prior(scatter=True, offsets_sampled=True, table=TABLE)
    p1 = rn.Prior(scatter=True, offsets_sampled=True, table=TABLE, eta_offsets=True)
    dd = np.array([0.01, -0.01, 0.02])
    assert rn.loglike(d, np.r_[X0, S3, dd, -0.45], p1) == pytest.approx(rn.loglike(d, np.r_[X0, S3, dd - 0.45 * LEVER], p0), rel=1e-12)
    assert p1.dists[p1.names.index("c_u")].std() == pytest.approx(0.02) and p0.dists[p0.names.index("c_u")].std() == pytest.approx(0.5)
    w = rn.Prior(scatter=True, offsets_sampled=True, table=TABLE, width_scale=2.0, sigma_R=True, beta_eta=("L",))
    assert w.dists[w.names.index("beta_eta_L")].std() == pytest.approx(0.2)
    for p in (p0, p1, w):   # fast transform = scipy inverse CDFs
        u = np.random.default_rng(2).uniform(size=p.ndim)
        assert np.allclose(p.transform(u), [q.ppf(v) for q, v in zip(p.dists, u)], rtol=1e-9)


def test_new_options_refused_where_unused():
    g, make, _, _ = _mock(30)
    t = make(likelihood="student_t")
    with pytest.raises(ValueError, match="need covariates"):
        rn.check_compatible(t, rn.Prior(offsets_sampled=True, beta_R="L"))
    with pytest.raises(ValueError, match="unused parameters"):
        rn.check_compatible(make(covariance="independent"), rn.Prior(sigma_R=True))
    with pytest.raises(ValueError, match="prior table"):
        rn.Prior(width_scale=2.0)
    with pytest.raises(ValueError, match="lever"):
        rn.check_compatible(make(likelihood="student_t", covariates={"L": np.zeros(30)}), rn.Prior(offsets_sampled=True, beta_eta=("L",)))
