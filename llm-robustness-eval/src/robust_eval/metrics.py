"""Small-sample metrics, dependency-free so results are easy to audit."""
from __future__ import annotations

from collections import Counter
from math import comb, sqrt


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact (binomial) McNemar test on paired per-item correctness."""
    assert len(a_correct) == len(b_correct)
    b = sum(x and not y for x, y in zip(a_correct, b_correct))  # A right, B wrong
    c = sum(y and not x for x, y in zip(a_correct, b_correct))  # B right, A wrong
    n = b + c
    if n == 0:
        p = 1.0
    else:
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return {"a_only": b, "b_only": c, "discordant": n, "p_value": p, "n_items": len(a_correct)}


def auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie)  (Mann-Whitney)."""
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = 0.0
    for p in pos_scores:
        for q in neg_scores:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos_scores) * len(neg_scores))


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Macro F1 over `labels`; predictions outside `labels` (e.g. 'unparsed') count as misses."""
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        if tp + fp + fn == 0:
            continue  # class absent from both: skip rather than reward
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else float("nan")


def trustllm_f1(acc: float) -> float:
    """TrustLLM's ood_generalization 'F1': f1_score(y_true=correct/incorrect,
    y_pred=all 'correct', pos_label='correct') == 2*acc/(1+acc). Reported only for
    comparability with the paper; it is a monotone transform of accuracy."""
    return 2 * acc / (1 + acc) if acc == acc else float("nan")


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def confusion(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for t, p in zip(y_true, y_pred):
        out.setdefault(t, {}).setdefault(p, 0)
        out[t][p] += 1
    return out
