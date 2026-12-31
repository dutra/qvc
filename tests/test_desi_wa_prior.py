from qvc.hubble.hubble_model import get_model_params


def _bounds(profile):
    priors = get_model_params("Flatw0waCDM", prior_profile=profile)[0]
    return {k: tuple(float(x) for x in priors[k]) for k in ("w0", "wa", "Om0", "M0_agn")}


def test_desi_wa_profile_changes_only_wa():
    old, new = _bounds("centered_lcdm_om01"), _bounds("centered_lcdm_om01_desi_wa")
    assert old["wa"] == (-30.0, 30.0) and old["w0"] == (-3.0, 1.0)
    assert new["wa"] == (-3.0, 2.0)
    assert {k: v for k, v in new.items() if k != "wa"} == {k: v for k, v in old.items() if k != "wa"}
    assert _bounds("centered_lcdm")["wa"] == (-30.0, 30.0)
