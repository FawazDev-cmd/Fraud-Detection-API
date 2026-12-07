import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_default_discovery_only_collects_project_tests(tmp_path):
    project = Path(__file__).resolve().parents[1]
    shutil.copyfile(project / "pyproject.toml", tmp_path / "pyproject.toml")
    examples = {
        "tests/test_intended.py": "intended",
        "data/nested_checkout/tests/test_nested.py": "nested",
        "generated/test_generated.py": "generated",
        ".venv/test_environment.py": "environment",
        ".pytest_cache/test_cached.py": "cached",
    }
    for filename, name in examples.items():
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"def test_{name}():\n    pass\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": "", "PYTEST_PLUGINS": "", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    collected = [line for line in result.stdout.splitlines() if "::" in line]
    assert collected == ["tests/test_intended.py::test_intended"]
