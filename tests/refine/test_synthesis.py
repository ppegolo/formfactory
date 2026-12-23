"""The map coefficients of a refinement: the kinds of map and the file they are kept in."""

import numpy as np
import pytest

from formfactory.refine.synthesis import MapCoefficients


def _coefficients():
    k = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    fc = np.array([3.0, 2j, -2j, -1.0 + 1.0j, -1.0 - 1.0j])
    return MapCoefficients(k, np.array([4.0, 1.0, 1.0, 2.0, 2.0]), fc, np.diag([4.0, 5.0, 6.0]))


def test_every_kind_takes_the_phase_of_fc_and_its_own_amplitude():
    c = _coefficients()
    phase = np.exp(1j * np.angle(c.fc))
    np.testing.assert_allclose(c.values("fc"), c.fc)
    np.testing.assert_allclose(c.values("fo"), c.fo * phase)
    np.testing.assert_allclose(c.values("difference"), (c.fo - np.abs(c.fc)) * phase)
    np.testing.assert_allclose(c.values("2fo-fc"), (2 * c.fo - np.abs(c.fc)) * phase)


def test_the_mean_of_the_map_is_f000_over_the_volume():
    grid = _coefficients().map("fc", spacing=1.0)
    assert grid.mean() == pytest.approx(3.0 / 120.0)


def test_the_coefficients_survive_a_round_trip_through_their_file(tmp_path):
    c = _coefficients()
    c.save(tmp_path / "c.npz")
    again = MapCoefficients.load(tmp_path / "c.npz")
    for name in ("k", "fo", "fc", "cell"):
        np.testing.assert_array_equal(getattr(again, name), getattr(c, name))
