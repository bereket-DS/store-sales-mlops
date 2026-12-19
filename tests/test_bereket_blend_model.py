"""The blend model's input checks and routing (no trained model needed)."""

import numpy as np
import pandas as pd
import pytest

from src.bereket.blend_model import blend_log, bucket_masks, validate_rows

WINDOW = (pd.Timestamp("2017-08-16"), pd.Timestamp("2017-08-31"))
KNOWN = pd.DataFrame({"store_nbr": [1, 1, 2], "family": ["BREAD/BAKERY", "DAIRY", "DAIRY"]})


def rows(**change):
    base = {"id": [3000888, 3000889], "date": ["2017-08-16", "2017-08-31"],
            "store_nbr": [1, 2], "family": ["DAIRY", "DAIRY"], "onpromotion": [0, 3]}
    return pd.DataFrame({**base, **change})


def test_valid_rows_come_back_clean():
    out = validate_rows(rows(), WINDOW, KNOWN)
    assert list(out.columns) == ["id", "date", "store_nbr", "family", "onpromotion"]
    assert out["date"].dtype.kind == "M" and out["store_nbr"].dtype == "int64"


@pytest.mark.parametrize("change, message", [
    ({"date": ["2017-08-15", "2017-08-31"]}, "outside the forecast window"),
    ({"date": ["2017-08-16", "2017-09-01"]}, "outside the forecast window"),
    ({"store_nbr": [1, 99]}, "unknown store/family"),
    ({"family": ["DAIRY", "BOOKS"]}, "unknown store/family"),
    ({"onpromotion": [0, -1]}, "onpromotion must be >= 0"),
    ({"store_nbr": [1, 1], "date": ["2017-08-16", "2017-08-16"]}, "more than once"),
    ({"onpromotion": [0, None]}, "empty values"),
])
def test_bad_rows_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        validate_rows(rows(**change), WINDOW, KNOWN)


def test_missing_column_is_named():
    with pytest.raises(ValueError, match="missing columns: onpromotion"):
        validate_rows(rows().drop(columns="onpromotion"), WINDOW, KNOWN)


def test_every_day_goes_to_exactly_one_booster():
    days = np.arange(1, 17)
    masks = bucket_masks(days, [4, 8, 12, 16])
    assert sum(m.astype(int) for _, m in masks).tolist() == [1] * 16
    assert dict((L, days[m].tolist()) for L, m in masks)[8] == [5, 6, 7, 8]


def test_blend_is_a_weighted_mean_in_log_space():
    a, b = np.array([0.0, 9.0]), np.array([0.0, 99.0])
    assert np.allclose(blend_log([a, b], [1, 1]), [0.0, np.expm1((np.log(10) + np.log(100)) / 2)])
    assert np.allclose(blend_log([a, b], [3, 0]), a)       # weights are relative


def test_booster_loads_packed_or_already_unpacked(tmp_path):
    import gzip

    import lightgbm as lgb

    from src.bereket.blend_model import load_booster

    X = np.arange(40, dtype=float).reshape(20, 2)
    booster = lgb.train({"verbose": -1, "min_data_in_leaf": 2}, lgb.Dataset(X, X[:, 0]), num_boost_round=3)
    text = booster.model_to_string()
    for name, data in (("packed", gzip.compress(text.encode())), ("unpacked", text.encode())):
        (tmp_path / f"{name}.txt.gz").write_bytes(data)
        assert np.allclose(load_booster(tmp_path / name).predict(X), booster.predict(X))
