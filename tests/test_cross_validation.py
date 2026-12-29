"""Synthetic trial groups only. Check the actual fits as well as the reported splits."""

from math import expm1, sqrt
from unicodedata import normalize

import pytest

from grip_analysis import training
from grip_analysis.cross_validation import summarize
from grip_analysis.preview import predict


def group(*points):
    return {"points": [{"adc": adc, "kg": kg} for adc, kg in points]}


def validate(groups, people, criterion="loto"):
    settings = {"criterion": criterion, "ml": None}
    return training.cross_validate(groups, people, settings, progress=None, stop=None)


def test_trial_and_normalized_person_folds_are_disjoint_in_actual_fits(monkeypatch):
    # A unique interior ADC identifies each trial in the rows passed to fit().
    markers = {"a": 130, "b": 170, "c": 210, "d": 250}
    groups = {
        rid: group(*[(adc, 0.4 * expm1(adc / 120)) for adc in (100, marker, 310)])
        for rid, marker in markers.items()
    }
    people = {"a": " 김   A ", "b": normalize("NFD", "김 a"), "c": "B", "d": "C"}
    seen = []
    fit = training.fit

    def record(kind, data, settings):
        if kind == "isotonic":
            seen.append(sorted(adc for adc, _, _ in data if adc not in (100, 310)))
        return fit(kind, data, settings)

    monkeypatch.setattr(training, "fit", record)
    candidates, partition, metrics = validate(groups, people)
    reports = metrics["cross_validation"]
    assert {f["label"]: f["test"] for f in reports["lopo"]["folds"]} == {
        "김 a": ["a", "b"],
        "b": ["c"],
        "c": ["d"],
    }
    assert [f["test"] for f in reports["loto"]["folds"]] == [[rid] for rid in groups]
    expected = {tuple(groups)}
    for report in reports.values():
        assert report["best"] == "log"
        assert report["scores"]["log"]["mae"] < 1e-5
        assert report["scores"]["log"]["evaluated"] == 12
        for fold in report["folds"]:
            assert set(fold["train"]) == groups.keys() - set(fold["test"])
            expected.add(tuple(fold["train"]))
    # Single-trial people share the same training subset across the two schemes.
    assert sorted(seen) == sorted([markers[rid] for rid in ids] for ids in expected)
    assert partition == {"train": sorted(groups), "test": [], "validation": []}
    assert candidates["linear"]["x"] == [100, *markers.values(), 310]


def test_weighted_refit_but_pooled_errors_exclude_unsupported_adc():
    groups = {
        "a": group((100, 1), (200, 2)),
        "b": group((100, 2), (150, 4), (200, 5), (250, 6)),
    }
    candidates, _, metrics = validate(groups, {})
    # Each trial has unit weight. At 100 ADC the two weights are 1/2 and 1/4.
    assert predict(candidates["linear"], 100) == pytest.approx(4 / 3)
    report = metrics["cross_validation"]["loto"]
    # A held out gives errors [1, 3]. B held out gives [1, 2.5, 3] plus one
    # point at 250 ADC outside the training range. Pool once per supported point.
    assert report["scores"]["linear"] == pytest.approx(
        {
            "total": 6,
            "evaluated": 5,
            "coverage": 5 / 6,
            "mae": 2.1,
            "rmse": sqrt(26.25 / 5),
            "max": 3,
            "r2": 1 - 26.25 / 10.8,
            "within_05": 0,
            "within_1": 2 / 5,
        }
    )
    assert report["folds"][1]["scores"]["linear"]["coverage"] == 0.75


@pytest.mark.parametrize("criterion", ["loto", "lopo"])
def test_user_criterion_selects_the_matching_winner(criterion):
    # Each person repeats a different interior ADC. Interpolation can use an
    # identical point only when a second trial of that person remains in train.
    def repeated(mid):
        return group((40, expm1(0.4)), (mid, expm1(mid / 100) + 0.01), (220, expm1(2.2)))

    groups = {"a1": repeated(80), "a2": repeated(80), "b1": repeated(170), "b2": repeated(170)}
    _, _, metrics = validate(groups, {rid: rid[0] for rid in groups}, criterion)
    reports = metrics["cross_validation"]
    assert reports["loto"]["best"] in {"isotonic", "linear"}
    assert reports["lopo"]["best"] == "log"
    assert metrics["winner"] == reports[criterion]["best"]


@pytest.mark.parametrize(
    "people, reason",
    [({"a": "X"}, "미입력"), ({"a": " ", "b": "Y"}, "미입력"), ({"a": "X", "b": " x "}, "2명")],
)
def test_incomplete_or_single_person_keeps_loto_only(people, reason):
    groups = {"a": group((100, 1), (200, 2)), "b": group((100, 1), (200, 3))}
    _, _, metrics = validate(groups, people)
    reports = metrics["cross_validation"]
    assert reports["loto"]["best"] == metrics["winner"]
    assert not reports["lopo"]["folds"] and reports["lopo"]["best"] is None
    assert reason in reports["lopo"]["reason"]
    with pytest.raises(ValueError, match=reason):
        validate(groups, people, "lopo")


def test_incomplete_log_fit_cannot_win_by_omitting_a_fold():
    groups = {
        "a": group(*[(adc, expm1(adc / 100)) for adc in (50, 90, 150)]),
        "b": group(*[(adc, expm1(1) * adc / 100) for adc in (90, 100, 110)]),
    }
    candidates, _, metrics = validate(groups, {})
    report = metrics["cross_validation"]["loto"]
    assert "log" in candidates and "log" in report["folds"][0]["failures"]
    log = report["scores"]["log"]
    assert log["evaluated"] == 3 and report["scores"]["isotonic"]["evaluated"] == 4
    assert log["mae"] < report["scores"]["isotonic"]["mae"]
    assert metrics["winner"] != "log"


def test_no_coverage_prevents_ranking_and_constant_target_has_no_r2():
    assert summarize([(0.1, 0.12)] * 3, 3)["r2"] is None
    assert summarize([(2, 1.5), (2, 3)], 2)["r2"] is None
    assert summarize([(2, 1.5), (2, 3)], 2)["within_05"] == 0.5
    groups = {"a": group((100, 1), (200, 2)), "b": group((300, 3), (400, 4))}
    with pytest.raises(ValueError, match="공통 ADC"):
        validate(groups, {})


def test_insufficient_person_fold_does_not_block_trial_selection():
    groups = {
        "a1": group((100, 1), (200, 2)),
        "a2": group((100, 1), (200, 2)),
        "b1": group((150, 1.5)),
    }
    people = {rid: rid[0] for rid in groups}
    _, _, metrics = validate(groups, people)
    assert metrics["cross_validation"]["loto"]["best"]
    assert "범위 부족" in metrics["cross_validation"]["lopo"]["reason"]
    with pytest.raises(ValueError, match="범위 부족"):
        validate(groups, people, "lopo")
