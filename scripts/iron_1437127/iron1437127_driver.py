"""Joint MAP fit of one quasar with the qvc joint wrapper (unchanged), plus one opt-in configuration variant.

Like phase2_C/small/code/map_driver_windows.py (memory-saving XLA flag), but on the current integration wrapper and
jaxsedfit main. The variant is a JSON file applied to the FitConfig that the wrapper builds, before the fit:

  {"set": {"agn.fit_spectrum_tilt": true, "likelihood.spectrum_student_t_df": 30.0, ...},
   "agn_priors": {"uv_slope": {"dist": "Normal", "loc": 0.0, "scale": 0.3}, ...},       # prior_config.agn fields
   "spectral_feature_priors": {"feii_fwhm": {"dist": "LogNormal", "loc": 8.0, "scale": 0.4}, ...},  # agn field
   "mask_rest": [[3500.0, 3700.0], ...],                                                  # spectral pixels dropped
   "keep_rest": [[1690.0, 1705.0], ...]}                       # keep only these spectral pixels (continuum anchor)

With IRON_CONFIG_DUMP=<path>, the final FitConfig (to_dict) is written there as JSON before the fit.

usage: python iron1437127_driver.py --variant <json or ''> <wrapper arguments...>
"""
import atexit
import json
import os
import resource
import sys
import time

_T0 = time.time()
atexit.register(lambda: print(f"[iron] maxrss_kb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} "
                              f"wall_s {time.time() - _T0:.0f}", file=sys.stderr, flush=True))
import qvc.spectra.fit_spectra  # noqa: F401,E402  (overwrites XLA_FLAGS at import)

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_disable_hlo_passes=simplify-while-loops"
import numpy as np  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import jaxsedfit  # noqa: E402
import qvc.spectra.fit_spectra_jaxsedfit_joint as J  # noqa: E402

argv = sys.argv[1:]
VARIANT = {}
if argv and argv[0] == "--variant":
    path = argv[1]
    argv = argv[2:]
    if path:
        VARIANT = json.load(open(path))
unknown = set(VARIANT) - {"set", "agn_priors", "spectral_feature_priors", "mask_rest", "keep_rest", "comment"}
if unknown:
    raise SystemExit(f"unknown variant keys {sorted(unknown)}")


def _dist(spec):
    from jaxsedfit.spectral_reparameterization import TruncatedLogNormal
    d = dict(spec)
    name = d.pop("dist")
    if name == "Normal":
        return dist.Normal(d["loc"], d["scale"])
    if name == "LogNormal":
        return dist.LogNormal(d["loc"], d["scale"])
    if name == "TruncatedNormal":
        return dist.TruncatedNormal(d["loc"], d["scale"], low=d.get("low"), high=d.get("high"))
    if name == "TruncatedLogNormal":
        return TruncatedLogNormal(d["loc"], d["scale"], d["high"])
    if name == "Uniform":
        return dist.Uniform(d["low"], d["high"])
    raise SystemExit(f"unsupported dist {name}")


_orig_build = J.build_joint_config


def build_with_variant(*a, **k):
    config, phot = _orig_build(*a, **k)
    for dotted, value in (VARIANT.get("set") or {}).items():
        obj = config
        parts = dotted.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise SystemExit(f"no config field {dotted}")
        setattr(obj, parts[-1], value)
    for name, spec in (VARIANT.get("agn_priors") or {}).items():
        if not hasattr(config.prior_config.agn, name):
            raise SystemExit(f"no prior_config.agn field {name}")
        setattr(config.prior_config.agn, name, _dist(spec))
    if VARIANT.get("spectral_feature_priors"):
        config.agn.spectral_feature_priors = dict(VARIANT["spectral_feature_priors"])
    config.agn.__post_init__()  # coerce set values (e.g. an inline feii_template mapping), normalize priors
    if VARIANT.get("mask_rest") or VARIANT.get("keep_rest"):
        spec = config.spectroscopy
        z = float(config.observation.redshift)
        rest = np.asarray(spec.wave_obs, float) / (1.0 + z)
        keep = np.ones(rest.size, bool)
        for lo, hi in VARIANT.get("mask_rest") or []:
            keep &= ~((rest >= lo) & (rest <= hi))
        if VARIANT.get("keep_rest"):
            inside = np.zeros(rest.size, bool)
            for lo, hi in VARIANT["keep_rest"]:
                inside |= (rest >= lo) & (rest <= hi)
            keep &= inside
        for field in ("wave_obs", "fluxes", "errors", "mask"):
            setattr(spec, field, list(np.asarray(getattr(spec, field))[keep]))
        spec.wave_obs = [float(v) for v in spec.wave_obs]
        spec.fluxes = [float(v) for v in spec.fluxes]
        spec.errors = [float(v) for v in spec.errors]
        spec.mask = [bool(v) for v in spec.mask]
        print(f"[iron] masked {int((~keep).sum())} spectral pixels", file=sys.stderr, flush=True)
    config.validate()
    if os.environ.get("IRON_CONFIG_DUMP"):
        with open(os.environ["IRON_CONFIG_DUMP"], "w") as fh:
            json.dump(config.to_dict(), fh, default=str)
    print(f"[iron] variant applied: {json.dumps(VARIANT)}", file=sys.stderr, flush=True)
    return config, phot


J.build_joint_config = build_with_variant
print(f"[iron] jaxsedfit from {jaxsedfit.__file__}; qvc wrapper {J.__file__}; XLA_FLAGS={os.environ['XLA_FLAGS']}",
      file=sys.stderr, flush=True)
sys.argv = ["fit_spectra_jaxsedfit_joint"] + argv
J.main()
