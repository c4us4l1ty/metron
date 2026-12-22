"""Dependency-free statistical helpers (Student-t critical values).

Extracted from the old kernel module so domain modules and the pure-Python
measurement kernel share one implementation without a Rust/SciPy dependency.
"""

from __future__ import annotations

import math
from functools import lru_cache


@lru_cache(maxsize=4096)
def _ln_gamma(x: float) -> float:
    c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.3234287776531,
         -176.6150291621406, 12.507343278686905, -0.13857109526572012, 9.984369578019572e-6,
         1.5056327351493116e-7]
    if x < 0.5:
        return math.log(math.pi) - math.log(math.sin(math.pi * x)) - _ln_gamma(1.0 - x)
    x -= 1.0
    t = x + 7.5
    a = c[0] + sum(coefficient / (x + index) for index, coefficient in enumerate(c) if index)
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) >= 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) >= 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(_ln_gamma(a + b) - _ln_gamma(a) - _ln_gamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betai(0.5 * df, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


@lru_cache(maxsize=1024)
def t_critical_two_sided(alpha: float, df: float) -> float:
    """Two-sided Student-t critical value for significance ``alpha``.

    Cached: one analysis calls this dozens of times with the same
    (confidence level, degrees-of-freedom) pair, and each call runs a
    ~60-iteration bisection over the incomplete beta function.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    if not math.isfinite(df) or df <= 0:
        raise ValueError("degrees of freedom must be positive")
    target = 1.0 - alpha / 2.0
    low, high = 0.0, 1.0
    while _t_cdf(high, df) < target:
        high *= 2.0
        if high > 1e12:  # pragma: no cover - defensive
            break
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _t_cdf(middle, df) < target:
            low = middle
        else:
            high = middle
        if high - low < 1e-12 * (1.0 + high):
            break
    return 0.5 * (low + high)


__all__ = ["t_critical_two_sided"]
