"""Metrics, cost-based thresholds, paired uncertainty and drift."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraud_analyst.config import Costs


def total_cost(y, amount, flagged, costs: Costs) -> float:
    missed = (y == 1) & ~flagged
    wrong = (y == 0) & flagged
    return float(
        costs.loss_rate * amount[missed].sum()
        + costs.review * flagged.sum()
        + costs.friction * wrong.sum()
    )


def expected_saving(p, amount, costs: Costs):
    """Rupees a review is expected to save: loss avoided, less analyst time and friction."""
    return p * amount * costs.loss_rate - costs.review - (1 - p) * costs.friction


def best_threshold(y, amount, p, costs: Costs) -> float:
    """The cutoff on any score `p` that minimises total cost. Exact: every distinct score is considered."""
    order = np.argsort(-p, kind="stable")
    ys, amounts, ps = y[order], amount[order], p[order]
    saved = np.where(ys == 1, costs.loss_rate * amounts, -costs.friction) - costs.review
    gain = np.concatenate([[0.0], np.cumsum(saved)])
    last_of_tie = np.append(np.flatnonzero(np.diff(ps) != 0), len(ps) - 1)
    candidates = np.concatenate([[0], last_of_tie + 1])
    k = candidates[np.argmax(gain[candidates])]
    return float(np.nextafter(ps[0], np.inf)) if k == 0 else float(ps[k - 1])


def best_f1_threshold(y, p) -> float:
    """The cutoff that maximises F1, the balance of precision and recall."""
    order = np.argsort(-p, kind="stable")
    ps, hits = p[order], np.cumsum(y[order])
    last_of_tie = np.append(np.flatnonzero(np.diff(ps) != 0), len(ps) - 1)
    f1 = 2 * hits[last_of_tie] / (last_of_tie + 1 + max(y.sum(), 1))
    return float(ps[last_of_tie[np.argmax(f1)]])


def confusion(y, flagged) -> dict:
    """Counts and the usual scores. Accuracy is close to 1 whenever fraud is rare, even with no
    model, so `accuracy_if_nothing_flagged` is given beside it."""
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    recall, specificity = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
        "accuracy": (tp + tn) / len(y), "accuracy_if_nothing_flagged": (tn + fp) / len(y),
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def decision_quality(y, amount, flagged, costs: Costs) -> dict:
    tp = int((flagged & (y == 1)).sum())
    fraud_value = amount[y == 1].sum()
    return {
        **confusion(y, flagged),
        "flagged": int(flagged.sum()),
        "precision": tp / max(int(flagged.sum()), 1),
        "recall": tp / max(int((y == 1).sum()), 1),
        "false_positive_rate": float(flagged[y == 0].mean()),
        "fraud_value_captured": float(amount[flagged & (y == 1)].sum() / max(fraud_value, 1e-9)),
        "cost": total_cost(y, amount, flagged, costs),
        "cost_if_no_model": total_cost(y, amount, np.zeros_like(flagged), costs),
    }


def at_capacity(y, amount, p, days, per_day: int) -> dict:
    """What a team reviewing the `per_day` payments ranked highest by `p` each day would catch."""
    frame = pd.DataFrame({"y": y, "amount": amount, "p": p, "day": days})
    top = frame.sort_values("p", ascending=False, kind="stable").groupby("day").head(per_day)
    fraud = frame[frame.y == 1]
    return {
        "per_day": per_day,
        "precision": float(top.y.mean()),
        "recall": float(top.y.sum() / max(len(fraud), 1)),
        "fraud_value_captured": float(
            top.loc[top.y == 1, "amount"].sum() / max(fraud.amount.sum(), 1e-9)),
    }


def ranking(y, p) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}


def pr_curve(y, p, points: int = 120) -> list[dict]:
    precision, recall, _ = precision_recall_curve(y, p)
    grid = np.linspace(0, 1, points)
    # Highest precision available at each recall or better.
    envelope = np.maximum.accumulate(precision)
    values = np.interp(grid, recall[::-1], envelope[::-1])
    return [{"recall": float(r), "precision": float(v)} for r, v in zip(grid, values, strict=True)]


def paired_bootstrap(y, p_new, p_old, days, rounds: int = 300, seed: int = 0) -> dict:
    """PR-AUC difference, resampling whole days because payments within a day are related."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(days == d) for d in np.unique(days)]
    diffs = []
    for _ in range(rounds):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].any():
            diffs.append(
                average_precision_score(y[idx], p_new[idx])
                - average_precision_score(y[idx], p_old[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    difference = average_precision_score(y, p_new) - average_precision_score(y, p_old)
    return {"difference": float(difference), "ci_low": float(low), "ci_high": float(high)}


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. Missing values form their own bucket."""
    if isinstance(expected.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(
        expected):
        e, a = expected.astype(object), actual.astype(object)
        keys = sorted(set(e.dropna()) | set(a.dropna()))
        e_counts = [(e == k).sum() for k in keys]
        a_counts = [(a == k).sum() for k in keys]
    else:
        edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
        e_counts = np.bincount(np.searchsorted(edges, expected.dropna()), minlength=len(edges) + 1)
        a_counts = np.bincount(np.searchsorted(edges, actual.dropna()), minlength=len(edges) + 1)
    e_share = np.append(e_counts, expected.isna().sum()) / len(expected)
    a_share = np.append(a_counts, actual.isna().sum()) / len(actual)
    e_share, a_share = np.clip(e_share, 1e-4, None), np.clip(a_share, 1e-4, None)
    return float(((a_share - e_share) * np.log(a_share / e_share)).sum())
