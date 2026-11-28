"""self_interest ranks moon / hog / QS-stop via z_i − mean(z)."""

from __future__ import annotations

import numpy as np

from hearts.perfect.encode import normalize_scores, relative_round_points
from hearts.perfect.regimes import Regime


def _obj(points, acting: int) -> float:
    return Regime.self_interest().objective(normalize_scores(points), acting)


def test_utility_is_own_minus_mean() -> None:
    u = Regime.self_interest().utility_matrix()
    assert np.allclose(u, np.eye(4) - 0.25)
    z = np.array([1.0, -1.0, 0.0, 0.0])
    assert np.isclose(_obj([0, 26, 13, 13], 0), float(u[0] @ normalize_scores([0, 26, 13, 13])))
    assert np.isclose(float(u[0] @ z), z[0] - z.mean())


def test_moon_zero_beats_flat_zero() -> None:
    moon = _obj([0, 26, 26, 26], 0)
    flat = _obj([0, 13, 13, 0], 0)
    hog_nothing_else = _obj([0, 0, 0, 26], 0)
    assert moon > flat
    assert moon > hog_nothing_else
    assert relative_round_points([0, 26, 26, 26])[0] < relative_round_points([0, 13, 13, 0])[0]


def test_moon_victim_beats_hogging_twenty_five() -> None:
    victim = _obj([26, 26, 26, 0], 0)
    hog = _obj([25, 1, 0, 0], 0)
    assert victim > hog
    assert relative_round_points([26, 26, 26, 0])[0] < relative_round_points([25, 1, 0, 0])[0]


def test_qs_stop_equals_moon_victim() -> None:
    victim = _obj([26, 26, 26, 0], 0)
    qs_stop = _obj([13, 0, 0, 13], 0)
    assert np.isclose(victim, qs_stop)
    assert np.isclose(relative_round_points([26, 26, 26, 0])[0], 6.5)
    assert np.isclose(relative_round_points([13, 0, 0, 13])[0], 6.5)


def test_versus_still_raw_target_points() -> None:
    u = Regime.versus(1).utility_matrix()
    assert np.allclose(u[:, 1], [-1.0, 1.0, -1.0, -1.0])
    z = normalize_scores([0, 13, 0, 13])
    assert np.isclose(Regime.versus(1).objective(z, 1), z[1])
    assert np.isclose(Regime.versus(1).objective(z, 0), -z[1])
