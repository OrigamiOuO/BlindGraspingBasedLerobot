"""Smoke test: verify gait module functionality."""

import jax.numpy as jp


def test_gait_phases():
    """Test that GAIT_PHASES has expected structure."""
    from fulltac_sys.env.gait import GAIT_PHASES
    assert isinstance(GAIT_PHASES, dict)
    # Should contain common gaits
    assert len(GAIT_PHASES) > 0
    for gait_name, phases in GAIT_PHASES.items():
        assert len(phases) == 4, f"Gait '{gait_name}' should have 4 phases"


def test_get_rz():
    """Test the get_rz swing height interpolation function."""
    from fulltac_sys.env.gait import get_rz
    import jax.numpy as jp
    result = get_rz(jp.array(0.0), 0.2)
    assert result.shape == (), "get_rz should return a scalar"
    # At phi=0 (stance starts), rz should be close to 0
    result_start = float(get_rz(jp.array(0.0), 0.0))
    assert abs(result_start - 0.0) < 0.01, f"Expected ~0, got {result_start}"


if __name__ == "__main__":
    test_gait_phases()
    test_get_rz()
    print("✅ All gait tests passed!")
