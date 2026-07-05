"""Smoke test: verify all core package imports work correctly."""


def test_fulltac_sys_import():
    """Test that the main package can be imported."""
    import fulltac_sys
    assert hasattr(fulltac_sys, "__version__")
    assert fulltac_sys.__version__ == "1.0.0"


def test_env_import():
    """Test that the env subpackage can be imported."""
    from fulltac_sys.env import gait
    from fulltac_sys.env import mjx_env
    from fulltac_sys.env import registry
    from fulltac_sys.env import reward
    assert hasattr(gait, "get_rz")
    assert hasattr(gait, "GAIT_PHASES")
    assert hasattr(registry, "load")
    assert hasattr(registry, "get_default_config")
    assert hasattr(reward, "tolerance")


def test_tactile_sim_import():
    """Test that the tactile_sim subpackage can be imported."""
    from fulltac_sys.tactile_sim import rbf
    from fulltac_sys.tactile_sim import mapper
    from fulltac_sys.tactile_sim import rot6d
    assert hasattr(rbf, "RBF")
    assert hasattr(mapper, "RBF")
    assert hasattr(rot6d, "compute_rotation_matrix_from_ortho6d")


def test_dm_control_suite_import():
    """Test that dm_control_suite task classes can be imported."""
    from fulltac_sys.env.dm_control_suite.cartpole import Balance as CartpoleBalance
    from fulltac_sys.env.dm_control_suite.acrobot import Balance as AcrobotBalance
    from fulltac_sys.env.dm_control_suite.reacher import Reacher
    assert isinstance(CartpoleBalance, type)
    assert isinstance(AcrobotBalance, type)
    assert isinstance(Reacher, type)


def test_locomotion_import():
    """Test that locomotion task classes can be imported."""
    from fulltac_sys.env.locomotion.go1.joystick import Joystick as Go1Joystick
    from fulltac_sys.env.locomotion.go1.base import Go1Env
    assert isinstance(Go1Joystick, type)
    assert isinstance(Go1Env, type)


def test_manipulation_import():
    """Test that manipulation task classes can be imported."""
    from fulltac_sys.env.manipulation.aloha.handover import HandOver
    from fulltac_sys.env.manipulation.aloha.base import AlohaEnv
    from fulltac_sys.env.manipulation.leap_hand.reorient import CubeReorient
    from fulltac_sys.env.manipulation.leap_hand.base import LeapHandEnv
    assert isinstance(HandOver, type)
    assert isinstance(AlohaEnv, type)
    assert isinstance(CubeReorient, type)
    assert isinstance(LeapHandEnv, type)


def test_pts_files_exist():
    """Test that the pts data files exist."""
    import os
    import fulltac_sys
    pts_dir = os.path.join(os.path.dirname(fulltac_sys.__file__), "env", "pts")
    for fname in ["leappts-4000.txt", "leapfsr-4000.txt", "leaptaxel-4000.txt"]:
        fpath = os.path.join(pts_dir, fname)
        assert os.path.isfile(fpath), f"Missing: {fpath}"


if __name__ == "__main__":
    test_fulltac_sys_import()
    test_env_import()
    test_tactile_sim_import()
    test_dm_control_suite_import()
    test_locomotion_import()
    test_manipulation_import()
    test_pts_files_exist()
    print("✅ All import tests passed!")
    test_env_import()
    test_tactile_sim_import()
    test_dm_control_suite_import()
    test_locomotion_import()
    test_manipulation_import()
    print("✅ All import tests passed!")
