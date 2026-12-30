"""Run a joint MAP variant, optionally retaining only selected rest-frame windows.

The joint fitter handles priors, masks, validation and native MAP starts.
The driver runs in a dedicated process, saving the effective configuration.
"""
import argparse
import atexit
import json
from pathlib import Path
import resource
import sys
import time


def keep_windows(config, windows):
    if not windows:
        return
    spec = config.spectroscopy
    scale = 1 + float(config.observation.redshift)
    indices = [i for i, wave in enumerate(spec.wave_obs)
               if any(lo <= wave / scale <= hi for lo, hi in windows)]
    for field in ("wave_obs", "fluxes", "errors", "mask"):
        values = getattr(spec, field)
        setattr(spec, field, [values[i] for i in indices])
    config.validate()


def main():
    start = time.monotonic()

    @atexit.register
    def report():
        print(f"[iron] maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} "
              f"wall_s {time.monotonic() - start:.0f}", file=sys.stderr)

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--variant", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    args, wrapper = parser.parse_known_args()
    variant = json.loads(args.variant.read_text()) if args.variant else {}
    windows = variant.pop("keep_rest", [])
    variant["map_starts_file"] = True
    path = args.run_dir / "joint_variant.json"
    path.write_text(json.dumps(variant))

    from qvc.spectra import fit_spectra_jaxsedfit_joint as joint

    apply = joint.apply_config_variant

    def apply_and_save(config, settings):
        config = apply(config, settings)
        keep_windows(config, windows)
        (args.run_dir / "config.json").write_text(json.dumps(config.to_dict(), default=str))
        return config

    joint.apply_config_variant = apply_and_save
    sys.argv = ["fit_spectra_jaxsedfit_joint", *wrapper, "--config-variant", str(path)]
    joint.main()


if __name__ == "__main__":
    main()
