"""Small statistical helpers."""
from __future__ import annotations

import math

from scipy.stats import norm, rankdata
import numpy as np


def wilson_interval(k: int, n: int, level: float = 0.95):
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return (float('nan'), float('nan'))
    z = float(norm.ppf(0.5 + level / 2)); p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def auc(score, positive):
    """Area under the ROC curve: P(score of a positive > score of a negative), ties count 1/2."""
    x = np.asarray(score, float); g = np.asarray(positive, bool)
    n1 = int(g.sum()); n0 = int((~g).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    rk = rankdata(x)
    return float((rk[g].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
