"""Synthetic controls for the star-only SDSS visit filter."""

import numpy as np
import pandas as pd
import pytest

from qvc.light_curve.sdss_visit_quality import (
    exposure_code,
    field_decisions,
    summarize_stars,
    visit_decisions,
)


def stars(n=11):
    ratios = np.linspace(0.99, 1.01, n)
    return pd.DataFrame(
        dict(code=110010, star_id=np.arange(n), **{b: ratios for b in "ugriz"})
    )


def decision(data):
    return field_decisions(summarize_stars(data)).iloc[0]


def test_griz_blackout_visible_without_a_valid_color():
    a = stars()
    a[list("griz")] -= 1.02
    d = decision(a)
    assert d.n_colors == 0 and d.n_bands == 5
    assert d.assessed and d.flagged and d.dim and not d.two_colors


def test_color_and_flux_tests_are_distinct():
    a = stars()
    a["g"] *= 0.85
    d = decision(a)
    assert d.bad_gr and not d.flagged
    a["i"] *= 0.85
    d = decision(a)
    assert d.flagged and d.two_colors and not (d.dim or d.bright)
    a = stars()
    a[list("ugriz")] *= 1.5
    assert decision(a).bright


def test_thresholds_and_support():
    assert not decision(stars(4)).assessed
    a = stars()
    a[list("griz")] = 0.70
    assert not decision(a).flagged
    a[list("griz")] = 0.69
    assert decision(a).flagged
    a = stars()
    a[list("ugriz")] = np.nan
    a.loc[:4, "g"] = 0.6
    a.loc[5:, "z"] = 1.5
    assert not decision(a).flagged
    b = summarize_stars(a)
    b.loc[:, "se"] = 0.9
    b.loc[b.title.eq("z"), "med"] = 0.4
    assert not field_decisions(b).flagged.any()


def test_color_pairs_use_the_same_stars():
    a = stars()
    a.loc[:5, "g"] = np.nan
    a.loc[6:, "r"] = np.nan
    s = summarize_stars(a).set_index("title")
    assert s.loc["g", "n"] == 5 and s.loc["r", "n"] == 6 and s.loc["gr", "n"] == 0
    with pytest.raises(ValueError, match="unique"):
        summarize_stars(pd.concat([a, a]))
    with pytest.raises(ValueError, match="one independent"):
        field_decisions(pd.concat([s.reset_index(), s.reset_index()]))


def test_protect_the_whole_target_visit_and_preserve_unknowns():
    a = stars()
    a[list("griz")] *= 0.1
    fields = field_decisions(summarize_stars(a))
    q = pd.DataFrame(
        dict(objectId=[1, 1, 2, 2, 2], run=1, camcol=1, field=[10, 10, 10, 10, 11],
             target=[False, True, False, False, False], flux=[4., -1., 7., 9., 0.]),
        index=[11, 7, 3, 3, 8],
    )
    flags = visit_decisions(q, fields)
    assert flags.index.equals(q.index)
    assert flags.drop_visit.tolist() == [False, False, True, True, False]
    assert flags.review_target.tolist() == [True, True, False, False, False]
    assert flags.assessed.tolist() == [True, True, True, True, False]
    pd.testing.assert_frame_equal(flags, visit_decisions(q.assign(flux=np.nan), fields))
    nullable = fields.astype({"assessed": "boolean", "flagged": "boolean"})
    pd.testing.assert_frame_equal(flags, visit_decisions(q, nullable))
    with pytest.raises(TypeError, match="flagged must be boolean"):
        visit_decisions(q, fields.assign(flagged="False"))
    with pytest.raises(ValueError):
        exposure_code(q.assign(field=10000))
    with pytest.raises(TypeError):
        visit_decisions(q.assign(target="False"), fields)


def test_missing_coverage_is_not_a_pass_and_counts_are_valid():
    f = summarize_stars(stars())
    for invalid in (np.inf, np.nan, -1, 6.5):
        with pytest.raises(ValueError, match="uncertainty or count"):
            field_decisions(f.assign(n=invalid))
    q = pd.DataFrame(dict(objectId=[1], run=1, camcol=1, field=10, target=False))
    flags = visit_decisions(q, field_decisions(f.iloc[:0]))
    assert not flags.assessed.any() and not flags.drop_visit.any()
