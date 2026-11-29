"""Numbers of one saved joint MAP bundle (run with the jaxsedfit that made it on PYTHONPATH).

W (UV Fe II strength): integral over rest 2,200-3,090 A of F_FeII / F_disk on the model's SED grid (the same model
arrays as fit_pages/scripts/bouchet/r01_render.py; checked against the old in-model W of the z1p4 baseline); also the
version that leaves out 2,700-2,900 A (Mg II). Log joint and its spectrum and SED log-likelihood terms at the MAP point
(trace of the fit's own model, as qvc claude/p2-fixed-feii-strength map_log_density_terms). Residual chi-square with
data errors and with the total sigma in rest windows. All MAP parameters. Pixel arrays (rest wave, data, error, model,
components) go to <out>.npz for the residual-pattern figures.

usage: python iron1437127_diag.py <bundle_samples.h5> <out.json>
"""
import json
import os
import sys

os.environ.setdefault("JAX_ENABLE_X64", "True")
import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from numpyro import handlers  # noqa: E402
import jaxsedfit  # noqa: E402
from jaxsedfit import JAXSEDFit  # noqa: E402

WINDOWS = {"2200_2600": (2200, 2600), "2600_2900": (2600, 2900), "2900_3090": (2900, 3090), "3100_3500": (3100, 3500),
           "3500_3900": (3500, 3900), "1700_2200": (1700, 2200), "3900_4300": (3900, 4300), "2200_3090": (2200, 3090),
           "1650_1760": (1650, 1760), "2040_2110": (2040, 2110), "2200_2280": (2200, 2280), "2290_2360": (2290, 2360),
           "2940_3010": (2940, 3010), "3010_3110": (3010, 3110)}
BALMER_VEL_LIMIT = 10000.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

bundle, out = sys.argv[1:3]
F = JAXSEDFit.load(bundle)
z = float(F.config.observation.redshift)
st = F._ensure_fit_state()
samples = st.samples
point = {k: np.asarray(v)[0] for k, v in samples.items()}
res = {"bundle": os.path.abspath(bundle), "jaxsedfit": jaxsedfit.__file__, "z": z}

# log density terms at the MAP point
model = handlers.substitute(handlers.seed(F._model, jax.random.PRNGKey(0)), data=point)
tr = handlers.trace(model).get_trace()
total, terms, unsub = 0.0, {}, []
for name, site in tr.items():
    if site["type"] != "sample":
        continue
    v = float(np.sum(np.asarray(site["fn"].log_prob(site["value"]))))
    total += v
    terms[name] = v
    if not site.get("is_observed") and name not in point:
        unsub.append(name)
res["log_joint"] = total
res["loglike_spectrum"] = terms.get("spectroscopy_loglike_factor", np.nan)
res["loglike_sed"] = terms.get("photometry_loglike", np.nan)
res["log_prior"] = total - sum(v for k, v in terms.items() if k in ("spectroscopy_loglike_factor", "photometry_loglike"))
res["unsubstituted"] = sorted(unsub)
res["feature_log_prior"] = {k: v for k, v in terms.items() if k.startswith("spectral_") and ("feii" in k or "balmer" in k)}
losses = np.asarray((getattr(F, "map_result", None) or {}).get("losses", []), float)
res["final_loss"] = float(losses[-1]) if losses.size else None

# scalar parameters
scal = {}
for k, v in point.items():
    a = np.asarray(v)
    if a.size == 1 and np.isfinite(a).all():
        scal[k] = float(a.ravel()[0])
res["params"] = scal
bv = scal.get("spectral_balmer_vel", np.nan)
res["balmer_vel_kms"] = bv
res["balmer_vel_at_bound"] = bool(bv >= BALMER_VEL_LIMIT * (1 - 1e-3))
fw = scal.get("spectral_feii_fwhm", np.nan)
res["feii_fwhm_kms"] = fw
res["feii_fwhm_at_bound"] = bool(fw >= 10000.0 * (1 - 1e-3))
res["feii_shift"] = scal.get("spectral_feii_shift", np.nan)
res["feii_shift_at_bound"] = bool(abs(res["feii_shift"]) >= 0.01 * (1 - 1e-3))

# prediction
P = F.predict(kind="plot", extra_return_sites=("spectrum_sigma_tot",))
res["prediction_keys"] = sorted(P.keys())


def med(k):
    a = np.asarray(P[k], float)
    return np.nanmedian(a, axis=0).ravel() if a.ndim > 1 else a.ravel()


ow = med("obs_wave")
sw = ow / (1 + z)
disk = med("disk_obs_sed") if "disk_obs_sed" in P else None
fe = med("spectral_feii_obs_sed") if "spectral_feii_obs_sed" in P else None
bc = med("spectral_balmer_obs_sed") if "spectral_balmer_obs_sed" in P else None
if disk is not None and fe is not None:
    m = (sw >= 2200) & (sw <= 3090) & (disk > 0)
    ratio = np.where(m, fe / np.where(disk > 0, disk, 1), 0)
    res["W_sedgrid"] = float(np.trapezoid(ratio[m], sw[m]))
    m2 = m & ~((sw > 2700) & (sw < 2900))
    res["W_sedgrid_exMgII"] = float(np.trapezoid(np.where(m2, ratio, 0), sw))
    res["n_sedgrid_2200_3090"] = int(m.sum())
    if bc is not None:
        res["bc_over_disk_3000"] = float(np.interp(3000, sw, bc) / np.interp(3000, sw, disk))
        res["feii_over_disk_2500"] = float(np.interp(2500, sw, fe) / np.interp(2500, sw, disk))

# pixels
ctx = F.context
mask = np.asarray(ctx.spec_mask, bool)
wobs = np.asarray(ctx.spec_wave_obs, float)
data = np.asarray(ctx.spec_fluxes, float)
err = np.asarray(ctx.spec_errors, float)
from jaxsedfit.spectral_contract import SpectralSites  # noqa: E402

mod = med(SpectralSites.MODEL_FLUX) if SpectralSites.MODEL_FLUX in P else None
sig = med("spectrum_sigma_tot") if "spectrum_sigma_tot" in P else None
rest = wobs / (1 + z)
arrays = dict(rest=rest, data=data, err=err, mask=mask)
if mod is not None and mod.shape == data.shape:
    arrays["model"] = mod
    r_err = (data - mod) / err
    res["chi2_dataerr"], res["chi2_totsig"], res["npix"], res["mean_resid"] = {}, {}, {}, {}
    for name, (lo, hi) in WINDOWS.items():
        pick = mask & (rest >= lo) & (rest < hi) & np.isfinite(r_err)
        res["chi2_dataerr"][name] = float(np.sum(r_err[pick] ** 2))
        res["npix"][name] = int(pick.sum())
        res["mean_resid"][name] = float(np.mean(r_err[pick])) if pick.any() else None
        if sig is not None and sig.shape == data.shape:
            res["chi2_totsig"][name] = float(np.sum(((data - mod) / sig)[pick] ** 2))
    pick = mask & np.isfinite(r_err)
    res["chi2_dataerr_all"] = float(np.sum(r_err[pick] ** 2))
    res["npix_all"] = int(pick.sum())
if sig is not None:
    arrays["sigma_tot"] = sig
for k in P:
    a = np.asarray(P[k])
    if k.startswith("spectral_") and a.shape[-1:] == data.shape and k.endswith(("model", "_flux")):
        arrays[k] = med(k)
arrays["sed_rest"] = sw
for k in ("disk_obs_sed", "spectral_feii_obs_sed", "spectral_balmer_obs_sed", "host_obs_sed", "agn_obs_sed"):
    if k in P:
        arrays[k] = med(k)
np.savez(out.replace(".json", ".npz"), **arrays)
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps({k: res.get(k) for k in ("W_sedgrid", "W_sedgrid_exMgII", "loglike_spectrum", "loglike_sed",
                                          "log_joint", "balmer_vel_kms", "balmer_vel_at_bound", "feii_fwhm_kms")},
                 default=float))
