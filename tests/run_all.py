"""Master smoke test runner for FullTacSys.

Usage:
    cd opensource_code
    PYTHONPATH=. python tests/run_all.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def run_all_tests():
    """Run all smoke tests and report results."""
    print("=" * 60)
    print("FullTacSys Smoke Tests")
    print("=" * 60)

    passed = 0
    failed = 0
    errors = []

    test_scripts = [
        "test_imports",
        "test_configs",
        "test_gait",
        "test_reward",
        "test_tactile_sim",
    ]

    for script in test_scripts:
        print(f"\n--- {script}.py ---")
        try:
            with open(os.path.join(os.path.dirname(__file__), f"{script}.py")) as f:
                code = compile(f.read(), f"{script}.py", "exec")
            exec(code, {"__name__": "__main__"})
            passed += 1
            print(f"✅ {script} PASSED")
        except Exception as e:
            failed += 1
            errors.append((script, str(e)))
            print(f"❌ {script} FAILED: {e}")

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(test_scripts)}")
    if errors:
        print("\nFailures:")
        for name, err in errors:
            print(f"  - {name}: {err}")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
