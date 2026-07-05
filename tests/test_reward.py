"""Smoke test: verify reward tolerance functions."""

import jax.numpy as jp


def test_tolerance_shapes():
    """Test that tolerance functions return correct shapes."""
    from fulltac_sys.env.reward import tolerance

    x = jp.array([0.0, 0.1, 0.5, 1.0])
    
    # Test various sigmoid types
    for sigmoid_type in ["gaussian", "hyperbolic", "long_tail", "reciprocal",
                        "cosine", "linear", "quadratic", "tanh_squared"]:
        result = tolerance(x, bounds=(0.0, 0.5), margin=0.1,
                          sigmoid=sigmoid_type)
        assert result.shape == x.shape, f"Wrong shape for {sigmoid_type}"
        assert jp.all(result >= 0.0), f"Negative reward for {sigmoid_type}"
        assert jp.all(result <= 1.0), f"Reward > 1 for {sigmoid_type}"


def test_tolerance_at_zero():
    """Test that tolerance returns 1.0 when x=0 and bounds include 0."""
    from fulltac_sys.env.reward import tolerance

    result = tolerance(jp.zeros(1), bounds=(-0.1, 0.1), margin=0.0)
    assert jp.allclose(result, 1.0, atol=1e-6)


if __name__ == "__main__":
    test_tolerance_shapes()
    test_tolerance_at_zero()
    print("✅ All reward tests passed!")
