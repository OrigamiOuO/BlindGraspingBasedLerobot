"""Smoke test: verify tactile simulation RBF kernel."""

import torch


def test_rbf_init():
    """Test RBF initialization."""
    from fulltac_sys.tactile_sim.rbf import RBF
    rbf = RBF(sigma=1.0, alpha=1000)
    assert rbf.sigma == 1.0
    assert rbf.alpha == 1000


def test_rbf_kernel():
    """Test RBF kernel computation."""
    from fulltac_sys.tactile_sim.rbf import RBF
    rbf = RBF(sigma=1.0, alpha=1000)
    distances = torch.tensor([0.0, 0.5, 1.0, 2.0])
    result = rbf.kernal(distances)
    assert result.shape == distances.shape
    # At distance 0, kernel should be 1.0
    assert torch.allclose(result[0], torch.tensor(1.0), atol=1e-6)
    # Values should decrease with distance
    assert result[0] > result[1] > result[2] > result[3]


def test_rbf_mapper_alias():
    """Test that mapper.RBF is the same as rbf.RBF."""
    from fulltac_sys.tactile_sim.rbf import RBF as RBF_rbf
    from fulltac_sys.tactile_sim.mapper import RBF as RBF_mapper
    assert RBF_rbf is RBF_mapper, "mapper.RBF should be the same class as rbf.RBF"


def test_rot6d():
    """Test compute_rotation_matrix_from_ortho6d."""
    from fulltac_sys.tactile_sim.rot6d import compute_rotation_matrix_from_ortho6d
    rot6d = torch.randn(2, 6)
    mat = compute_rotation_matrix_from_ortho6d(rot6d)
    assert mat.shape == (2, 3, 3)
    # Should be valid rotation matrices (determinant ~1)
    det = torch.linalg.det(mat)
    assert torch.allclose(det, torch.ones_like(det), atol=1e-4)


if __name__ == "__main__":
    test_rbf_init()
    test_rbf_kernel()
    test_rbf_mapper_alias()
    test_rot6d()
    print("✅ All tactile sim tests passed!")
