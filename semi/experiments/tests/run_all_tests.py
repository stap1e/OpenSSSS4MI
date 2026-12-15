# Minimal CPU test runner: no pytest dependency. Runs every test_*.py in this
# directory, aggregates PASS/FAIL with messages, exits non-zero on any failure.
# Smoke-usable without CUDA and without any dataset mounted (test ix).
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))


def main():
    test_files = sorted(f for f in os.listdir(HERE)
                        if f.startswith('test_') and f.endswith('.py'))
    total, failed = 0, []
    t0 = time.time()
    for tf in test_files:
        mod_name = tf[:-3]
        print(f'\n=== {mod_name} ===')
        try:
            mod = importlib.import_module(
                f'semi.experiments.tests.{mod_name}')
        except Exception:
            # fall back to file-path import (repo has no installed package)
            from importlib import util
            spec = util.spec_from_file_location(
                mod_name, os.path.join(HERE, tf))
            mod = util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        try:
            if hasattr(mod, "run_tests"):
                messages = mod.run_tests()
            else:
                # 两个独立回归模块只提供无参 test_*，不能因缺少聚合入口漏测。
                checks = [getattr(mod, key) for key in sorted(vars(mod)) if key.startswith("test_")]
                if not checks:
                    raise RuntimeError(f"No checks found in {mod_name}")
                messages = [check() or check.__name__ for check in checks]
            for msg in messages:
                total += 1
                print(f'  PASS: {msg}')
        except Exception as e:
            total += 1
            failed.append((mod_name, repr(e)))
            print(f'  FAIL: {mod_name}: {e}')
            traceback.print_exc()
    dt = time.time() - t0
    print(f'\n===== {total - len(failed)}/{total} checks passed in {dt:.1f}s =====')
    if failed:
        for name, err in failed:
            print(f'FAILED: {name}: {err}')
        sys.exit(1)
    print('ALL TESTS PASS')


if __name__ == '__main__':
    main()
