"""The shared model contract check and the champion choice (no DagsHub needed)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.common.contract import ContractError, check_model
from src.common.registry import pick_champion, save_best

TEST = pd.DataFrame({
    "id": np.arange(100, 140), "date": ["2017-08-16"] * 40, "store_nbr": np.arange(40) % 3 + 1,
    "family": ["DAIRY"] * 40, "onpromotion": np.arange(40) % 2,
})


class Model:
    """A fake model: sales = 10 * store_nbr + onpromotion, then `spoil` changes the output."""

    def __init__(self, spoil=None):
        self.spoil = spoil

    def predict(self, rows):
        out = pd.DataFrame({"id": rows["id"].to_numpy(),
                            "sales": 10.0 * rows["store_nbr"].to_numpy() + rows["onpromotion"].to_numpy()})
        return self.spoil(out, rows) if self.spoil else out


def test_a_good_model_passes():
    check = check_model(Model(), TEST, sample_rows=10)
    assert check["rows"] == 40 and check["part_rows"] == 10


@pytest.mark.parametrize("spoil, message", [
    (lambda out, rows: out.rename(columns={"sales": "pred"}), "columns must be exactly"),
    (lambda out, rows: out.iloc[::-1], "input order"),
    (lambda out, rows: out.head(5), "rows for"),
    (lambda out, rows: out.assign(sales=-1.0), "negative"),
    (lambda out, rows: out.assign(sales=np.nan), "missing"),
    (lambda out, rows: out["sales"], "must return a DataFrame"),
    # the answer for a row depends on how many rows were asked for
    (lambda out, rows: out.assign(sales=out["sales"] + len(rows)), "differ from the full run"),
])
def test_contract_breaks_are_caught(spoil, message):
    with pytest.raises(ContractError, match=message):
        check_model(Model(spoil), TEST, sample_rows=10)


def version(v, **tags):
    return SimpleNamespace(version=str(v), tags=tags)


def test_champion_is_the_lowest_rmsle():
    versions = [version(1, author="tehreem", rmsle_val="0.42433"),
                version(2, author="bereket", rmsle_val="0.39056"),
                version(3, author="fanuel", rmsle_val="0.40860")]
    assert pick_champion(versions).version == "2"


def test_champion_ignores_unscored_versions_and_prefers_newest_on_a_tie():
    versions = [version(1, rmsle_val="0.4"), version(2), version(3, rmsle_val="bad"), version(4, rmsle_val="0.4")]
    assert pick_champion(versions).version == "4"
    assert pick_champion([version(1)]) is None


def test_save_best_refuses_bad_input(tmp_path):
    with pytest.raises(ValueError, match="author must be one of"):
        save_best(tmp_path, author="someone", rmsle_val=0.4, experiment="x")
    with pytest.raises(ValueError, match="does not look like an RMSLE"):
        save_best(tmp_path, author="bereket", rmsle_val=0, experiment="x")
    with pytest.raises(ValueError, match="not a saved MLflow model"):
        save_best(tmp_path, author="bereket", rmsle_val=0.4, experiment="x")


def test_member_code_packed_in_a_model_is_found_next_to_the_app(tmp_path, monkeypatch):
    """The app's image has only src/common; a model brings its owner's code in code/src/<member>/."""
    import importlib
    import sys

    import src
    from src.common.registry import use_packed_code

    member = tmp_path / "code" / "src" / "zz_member"
    member.mkdir(parents=True)
    (member / "__init__.py").write_text("")
    (member / "model.py").write_text("WHO = 'packed in the model'\n")
    monkeypatch.setattr(src, "__path__", list(src.__path__))      # put the real path back afterwards
    try:
        use_packed_code(tmp_path)
        use_packed_code(tmp_path)                                    # a second load adds nothing
        assert importlib.import_module("src.zz_member.model").WHO == "packed in the model"
        assert src.__path__.count(str(tmp_path / "code" / "src")) == 1
        assert importlib.import_module("src.common.contract").__file__.startswith(src.__path__[0])
    finally:
        sys.modules.pop("src.zz_member.model", None)
        sys.modules.pop("src.zz_member", None)
