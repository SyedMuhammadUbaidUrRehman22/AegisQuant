"""Kupiec's test (1995): is a VaR exceeded as often as its confidence level says?"""

from __future__ import annotations

import math


def kupiec_p_value(breaches: int, forecasts: int, confidence: float) -> float:
    """How likely a right VaR is to give a breach count at least this far from the expected one.

    ``1 - confidence`` is the expected share of breaches. A small value means that the VaR is wrong,
    in either direction. The test only counts: it assumes that breaches are independent and does not
    notice clusters.

    It compares the likelihood of the count under the observed share and under the expected one.
    Twice the logarithm of their ratio follows a chi-squared distribution with one degree of
    freedom, a good approximation when many breaches are expected.
    """

    if not 0 <= breaches <= forecasts or forecasts == 0:
        raise ValueError(f"{breaches} breaches in {forecasts} forecasts are impossible")
    observed, expected = breaches / forecasts, 1.0 - confidence
    log_ratio = 0.0
    if breaches > 0:
        log_ratio += breaches * math.log(observed / expected)
    if breaches < forecasts:
        log_ratio += (forecasts - breaches) * math.log((1.0 - observed) / confidence)
    # erfc(sqrt(x)) is the probability that such a chi-squared variable exceeds 2 * x. Rounding can
    # make x slightly negative when both shares are equal.
    return math.erfc(math.sqrt(max(log_ratio, 0.0)))
