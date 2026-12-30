"""Only synthetic effective counts, no run products."""
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from qvc.hubble.integration_diagnostics import check_integration, report_frame


def test_clean_and_clipped(capsys):
    df = pd.DataFrame(dict(object_id=[1, 2], eiv_lc_ess=[100., 1.], eiv_selection_ess=[200., 4.]))
    fig = Figure()
    assert report_frame(fig, df, [False, True]) is None
    assert report_frame(fig, df[['object_id']]) is None
    assert not fig.texts and not capsys.readouterr().err


def test_one_object_dominates_either_integral(capsys):
    df = pd.DataFrame(dict(object_id=[7, 8, 9], eiv_lc_ess=[1., 222., 80.],
                           eiv_selection_ess=[7., 111., np.nan]))
    fig = Figure()
    text = report_frame(fig, df).get_text()
    err = capsys.readouterr().err
    assert text in err and "2/3 AGNs" in text and "selection 2" in text
    assert "LC worst ID 7" in err and "selection worst ID 9" in err
    assert "invalid" in text and "WARNING" in text


def test_alignment_and_single_selection_failure(capsys):
    with pytest.raises(ValueError):
        check_integration([1], [100.], [])
    assert "selection 1" in check_integration([42], [150.], [1.])
    assert "worst ID 42" in capsys.readouterr().err
