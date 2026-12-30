import numpy as np
import pandas as pd

from fraud_analyst.config import Costs
from fraud_analyst.evaluate import (
    at_capacity,
    best_f1_threshold,
    best_threshold,
    confusion,
    expected_saving,
    psi,
    total_cost,
)


def test_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    costs = Costs()
    for _ in range(20):
        y = (rng.random(200) < 0.1).astype(int)
        p = np.round(np.clip(rng.random(200) * 0.7 + y * 0.3, 0, 1), 2)
        amount = rng.lognormal(6, 1, 200)
        options = [total_cost(y, amount, p >= t, costs) for t in [*np.unique(p), 2.0]]
        chosen = total_cost(y, amount, p >= best_threshold(y, amount, p, costs), costs)
        assert np.isclose(chosen, min(options))


def test_confusion_counts_and_scores():
    y = np.array([1, 1, 0, 0, 0, 0])
    c = confusion(y, np.array([True, False, True, False, False, False]))
    assert (c["true_positives"], c["false_negatives"]) == (1, 1)
    assert (c["false_positives"], c["true_negatives"]) == (1, 3)
    assert c["f1"] == 0.5 and c["accuracy"] == c["accuracy_if_nothing_flagged"] == 4 / 6


def test_best_f1_matches_brute_force():
    rng = np.random.default_rng(1)
    y, p = (rng.random(200) < 0.2).astype(int), rng.random(200).round(2)
    y[:20], p[:20] = 1, 0.9
    score = lambda t: confusion(y, p >= t)["f1"]
    assert score(best_f1_threshold(y, p)) == max(score(t) for t in p)


def test_expected_saving_weighs_amount_and_probability():
    costs = Costs(review=60, friction=150, loss_rate=1)
    assert expected_saving(1.0, 1000, costs) == 940
    assert expected_saving(0.0, 1000, costs) == -210
    assert expected_saving(0.02, 50_000, costs) > 0 > expected_saving(0.02, 500, costs)


def test_flag_nothing_when_nothing_is_worth_flagging():
    p = np.array([0.2, 0.9])
    assert not (p >= best_threshold(np.array([0, 0]), np.array([10.0, 10.0]), p, Costs())).any()


def test_psi_is_zero_for_same_data_and_grows_with_shift():
    a = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi(a, a) < 1e-9
    assert psi(a, a + 1) > psi(a, a + 0.2) > 0
    assert psi(pd.Series(["x"] * 9 + ["y"]), pd.Series(["y"] * 9 + ["x"])) > 0.25


def test_capacity_takes_the_top_payments_each_day():
    result = at_capacity(np.array([1, 0, 0, 1]), np.ones(4), np.array([.9, .1, .8, .7]),
                         np.array([1, 1, 2, 2]), 1)
    assert result["precision"] == 0.5 and result["recall"] == 0.5
