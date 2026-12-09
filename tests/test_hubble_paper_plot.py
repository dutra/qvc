"""Smoke tests of the paper-style Hubble diagram on a tiny synthetic mock (no real data)."""

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from qvc.hubble import hubble_paper_plot as H


def _mock(n_agn=50, n_sn=30, n_post=300, seed=1, agn_offset_high_z=0.0):
    rng = np.random.default_rng(seed)
    truth = FlatLambdaCDM(H0=70.0, Om0=0.3)
    z = np.sort(rng.uniform(0.3, 3.4, n_agn))
    err = rng.uniform(0.3, 0.6, n_agn)
    mu = truth.distmod(z).value + rng.normal(0, 0.1, n_agn) - 1.0 + agn_offset_high_z * (z > 2.0)
    fit = (z >= H.FIT_Z_RANGE[0]) & (z <= H.FIT_Z_RANGE[1])
    residuals = pd.DataFrame({"object_id": [f"mock{i}" for i in range(n_agn)], "is_fit_selection": fit, "z": z,
                              "mu_obj": mu, "mu_obj_err": err})
    zs = np.sort(rng.uniform(0.012, 2.0, n_sn))
    sn = (zs, truth.distmod(zs).value + rng.normal(0, 0.05, n_sn), np.full(n_sn, 0.15))
    labels = ["Om0", "H0", "w0", "wa", "alpha_agn"]
    samples = np.column_stack([rng.normal(0.3, 0.03, n_post), rng.normal(70, 1, n_post), rng.normal(-1, 0.1, n_post),
                               rng.normal(0, 0.2, n_post), rng.normal(0, 1, n_post)])
    return residuals, sn, samples, labels


def _nonempty_pdf(path):
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 5000


@pytest.mark.parametrize("with_sn", [False, True])
@pytest.mark.parametrize("cosmo_model", ["FlatLambdaCDM", "FlatwCDM", "Flatw0waCDM"])
def test_variants_write_pdf(tmp_path, with_sn, cosmo_model):
    residuals, sn, samples, labels = _mock()
    out = tmp_path / "h.pdf"
    info = H.hubble_diagram_paper(out, residuals, samples, labels, label="mock, test", cosmo_model=cosmo_model,
                                  sn=sn, with_sn=with_sn)
    _nonempty_pdf(out)
    assert info["cosmo_model"] == cosmo_model
    assert info["n_out_of_fit"] > 0
    assert (len(info["sn_binned"]) > 0) == with_sn


def test_without_sn_data_and_older_columns(tmp_path):
    residuals, _, samples, labels = _mock()
    residuals = residuals.rename(columns={"mu_obj": "mu_obj_debiased", "mu_obj_err": "err_total"})
    residuals.loc[0, "mu_obj_debiased"] = np.nan  # no distance estimate: left out
    info = H.hubble_diagram_paper(tmp_path / "h.pdf", residuals, samples, labels[:2], label="mock")
    _nonempty_pdf(tmp_path / "h.pdf")
    assert info["agn_shift"] == 0.0 and info["cosmo_model"] == "FlatLambdaCDM"
    with pytest.raises(ValueError):
        H.hubble_diagram_paper(tmp_path / "x.pdf", residuals, samples, labels, label="mock", with_sn=True)


def test_residual_reference_switch(tmp_path):
    residuals, sn, samples, labels = _mock()
    a = H.hubble_diagram_paper(tmp_path / "a.pdf", residuals, samples, labels, label="m", sn=sn, resid_ref="sn")
    b = H.hubble_diagram_paper(tmp_path / "b.pdf", residuals, samples, labels, label="m", sn=sn, resid_ref="model")
    np.testing.assert_allclose(a["agn_binned_z"], b["agn_binned_z"])
    assert not np.allclose(a["agn_binned_resid"], b["agn_binned_resid"])
    with pytest.raises(ValueError):
        H.hubble_diagram_paper(tmp_path / "c.pdf", residuals, samples, labels, label="m", resid_ref="planck")


def test_off_scale_bins_drawn_as_arrows(tmp_path):
    residuals, sn, samples, labels = _mock(agn_offset_high_z=2.0)
    info = H.hubble_diagram_paper(tmp_path / "h.pdf", residuals, samples, labels, label="m", sn=sn, with_sn=True,
                                  resid_ref="sn")
    _nonempty_pdf(tmp_path / "h.pdf")
    assert info["n_off_scale_bins"] > 0


def test_cli_h5_and_npz(tmp_path):
    h5py = pytest.importorskip("h5py")
    residuals, sn, samples, labels = _mock()
    csv = tmp_path / "eiv_hubble_residuals.csv"
    residuals.to_csv(csv, index=False)
    pd.DataFrame({"z": sn[0], "mu": sn[1], "mu_err": sn[2]}).to_csv(tmp_path / "sn.csv", index=False)
    with h5py.File(tmp_path / "posterior.h5", "w") as fh:
        fh["flat_samples"] = samples
        fh["model_labels"] = np.array(labels, dtype="S")
    np.savez(tmp_path / "post.npz", post=samples, labels=np.array(labels))
    for post, extra in (("posterior.h5", []), ("post.npz", ["--with-sn", "--resid-ref", "model"])):
        out = tmp_path / f"{post}.pdf"
        info = H.main(["--residuals", str(csv), "--posterior", str(tmp_path / post), "--out", str(out),
                       "--label", "AGN only, mock", "--pantheon", str(tmp_path / "sn.csv"), *extra])
        _nonempty_pdf(out)
        assert info["cosmo_model"] == "Flatw0waCDM"
