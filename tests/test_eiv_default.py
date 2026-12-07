"""The latent-lf errors-in-variables likelihood is the default; eiv_mode="none" keeps the forward likelihood."""
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qvc.hubble import hubble_fit, hubble_likelihood, hubble_model
from qvc.hubble.hubble_eiv_lf import EIV_DEFAULT_MODE, EIV_MODE_LATENT_LF, EIV_MODE_NONE, resolve_eiv_mode

from test_hubble_fit_smoke import _agn_pivot_context, _make_fake_agn_sample, _make_fake_pantheon_sample

REPO = Path(__file__).resolve().parents[1]


def test_default_is_latent_lf_and_sn_only_fits_use_none():
    assert EIV_DEFAULT_MODE == EIV_MODE_LATENT_LF
    assert resolve_eiv_mode(None) == EIV_MODE_LATENT_LF
    assert resolve_eiv_mode(None, only_sna=True) == EIV_MODE_NONE
    assert resolve_eiv_mode("none") == EIV_MODE_NONE
    assert resolve_eiv_mode("latent_lf", only_sna=True) == EIV_MODE_LATENT_LF  # explicit choice is kept
    with pytest.raises(ValueError):
        resolve_eiv_mode("forward")


@pytest.mark.parametrize(
    "func",
    [hubble_likelihood.log_likelihood, hubble_fit.run_mcmc_pipeline, hubble_fit.run_single, hubble_fit._run_fit_stage],
)
def test_entry_points_default_to_the_resolved_default(func):
    assert inspect.signature(func).parameters["eiv_mode"].default is None


# Forward log-likelihood of the smoke-test sample at three parameter points, computed with the default
# arguments of log_likelihood before latent-lf became the default (eiv_mode then defaulted to "none").
_PREVIOUS_DEFAULT_LOGL = {0.3: -77.34723202724605, 0.5: -56.924895244124954, 0.7: -229.9743953092715}


@pytest.mark.parametrize("frac", sorted(_PREVIOUS_DEFAULT_LOGL))
def test_eiv_mode_none_reproduces_the_previous_default(frac):
    df_agn, df_pantheon = _make_fake_agn_sample(), _make_fake_pantheon_sample()
    priors, labels, _ = hubble_model.get_model_params("FlatLambdaCDM", only_sna=False)
    fields = hubble_model.agn_model_req_obs + hubble_model.agn_model_req_errs
    fields += ("apparent_mag_2500", "apparent_mag_2500_err", "z", "z_err", "object_id")
    theta = np.array([priors[k][0] + frac * (priors[k][1] - priors[k][0]) for k in labels], dtype=float)
    logl, blob = hubble_likelihood.log_likelihood(
        theta,
        agn_data={c: df_agn[c].to_numpy() for c in fields},
        pantheon_data={c: df_pantheon[c].to_numpy() for c in df_pantheon.columns},
        _sna_L=None,
        _sna_Lower=True,
        _sna_LogdetCov=None,
        cosmo_model="FlatLambdaCDM",
        completeness_params=None,
        z_pivot_agn=hubble_fit.z_pivot_agn,
        agn_pivot_context=_agn_pivot_context(df_agn),
        agn_calibrators_data=None,
        only_sna=False,
        use_full_cov=False,
        eiv_mode="none",
    )
    np.testing.assert_allclose(logl, _PREVIOUS_DEFAULT_LOGL[frac], rtol=1e-12, atol=0)
    assert np.asarray(blob).shape == (3, len(df_agn))


def _cli(*args):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO)]))
    return subprocess.run(
        [sys.executable, "-m", "qvc.hubble.hubble_fit", "--magnitude-convention", "dereddened",
         "--spectra_fit_csv", "missing.csv", *args, "missing.h5"],
        capture_output=True, text=True, env=env, cwd=REPO, timeout=300,
    )


@pytest.mark.parametrize("conflict", [["--use_jax"], ["--run", "full"], ["--fit_redshift_mean_term"]])
def test_cli_default_refuses_options_the_eiv_likelihood_does_not_support(conflict):
    out = _cli(*conflict)
    assert out.returncode != 0
    assert "[EIV] --eiv-mode not given: using 'latent-lf' (the default)." in out.stdout
    assert "--eiv-mode latent-lf (the default) requires" in out.stderr
    assert "Pass --eiv-mode none for the forward likelihood." in out.stderr


def test_cli_completeness_magnitude_defaults_to_attenuated_under_eiv():
    out = _cli("--use_jax")
    assert "[EIV] --completeness_magnitude not given: using 'attenuated' (the default for --eiv-mode latent-lf)." in out.stdout
    out = _cli("--use_jax", "--completeness_magnitude", "dereddened")
    assert "[EIV] WARNING: --completeness_magnitude dereddened with --eiv-mode latent-lf" in out.stdout
