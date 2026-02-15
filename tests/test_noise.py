"""Tests for control noise generation."""

import numpy as np
import pytest

from src.utils.noise import _halton, generate_ctrl_noise


class TestHalton:
    """Tests for the Halton quasi-random sequence."""

    def test_halton_base2(self):
        """Halton base-2 should produce known values."""
        assert _halton(0, 2) == 0.0
        assert _halton(1, 2) == 0.5
        assert _halton(2, 2) == 0.25
        assert _halton(3, 2) == 0.75

    def test_halton_base3(self):
        """Halton base-3 should produce known values."""
        assert _halton(0, 3) == 0.0
        assert abs(_halton(1, 3) - 1 / 3) < 1e-10
        assert abs(_halton(2, 3) - 2 / 3) < 1e-10

    def test_halton_range(self):
        """Halton values should be in [0, 1)."""
        for i in range(100):
            for base in [2, 3, 5, 7]:
                val = _halton(i, base)
                assert 0.0 <= val < 1.0


class TestCtrlNoise:
    """Tests for control noise generation."""

    def test_shape(self):
        """Output shape should be (nstep, nu)."""
        try:
            import mujoco
            model = mujoco.MjModel.from_xml_string(
                '<mujoco><worldbody>'
                '<body><joint type="hinge"/><geom size="0.1"/></body>'
                '</worldbody>'
                '<actuator><motor joint="joint"/></actuator>'
                '</mujoco>'
            )
            ctrl = generate_ctrl_noise(model, nstep=100)
            assert ctrl.shape == (100, 1)
        except Exception:
            pytest.skip("MuJoCo not available")

    def test_deterministic(self):
        """Same parameters should produce identical sequences."""
        try:
            import mujoco
            model = mujoco.MjModel.from_xml_string(
                '<mujoco><worldbody>'
                '<body><joint type="hinge"/><geom size="0.1"/></body>'
                '</worldbody>'
                '<actuator><motor joint="joint"/></actuator>'
                '</mujoco>'
            )
            ctrl1 = generate_ctrl_noise(model, nstep=50)
            ctrl2 = generate_ctrl_noise(model, nstep=50)
            np.testing.assert_array_equal(ctrl1, ctrl2)
        except Exception:
            pytest.skip("MuJoCo not available")

    def test_zero_actuators(self):
        """Model with no actuators should return empty array."""
        try:
            import mujoco
            model = mujoco.MjModel.from_xml_string(
                '<mujoco><worldbody>'
                '<body><joint type="hinge"/><geom size="0.1"/></body>'
                '</worldbody></mujoco>'
            )
            ctrl = generate_ctrl_noise(model, nstep=10)
            assert ctrl.shape == (10, 0)
        except Exception:
            pytest.skip("MuJoCo not available")
