import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("ILMlip", "fold_charge_spin", "load", "load_calculator")


def run(code, *args, path=(), **kw):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*map(str, path), str(ROOT)]), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, *args, "-c", code] if code else [sys.executable, *args],
                          capture_output=True, text=True, env=env, cwd=ROOT, **kw)


def test_import_is_light():
    out = run("import sys, ilmlip; print(ilmlip.__version__, any(m.split('.')[0] in ('torch', 'jax') for m in sys.modules))")
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["1.0.0", "False"]


def test_public_names():
    code = ("import ilmlip, ilmlip.calculator, ilmlip.model as m\n"
            "assert ilmlip.load_calculator is ilmlip.calculator.load_calculator\n"
            "assert all(getattr(ilmlip, n) is getattr(m, n) for n in ('ILMlip', 'fold_charge_spin', 'load'))\n"
            "assert ilmlip.calculator is __import__('sys').modules['ilmlip.calculator'] and ilmlip.model is m\n"
            "from ilmlip import load_calculator\n"
            "assert load_calculator.__doc__ and load_calculator is ilmlip.calculator.load_calculator\n"
            "ns = {}; exec('from ilmlip import *', ns)\n"
            "assert {n for n in ns if n != '__builtins__'} == set(ilmlip.__all__)\n"
            "assert set(ilmlip.__all__) <= set(dir(ilmlip)) and '__version__' in dir(ilmlip)\n"
            "assert not hasattr(ilmlip, 'nonexistent')\n")
    out = run(code)
    assert out.returncode == 0, out.stderr
    assert sorted(__import__("ast").literal_eval(run("import ilmlip; print(ilmlip.__all__)").stdout)) == sorted(NAMES)


@pytest.mark.parametrize("exc", ["ImportError('torch is broken')", "OSError('libcudnn.so: cannot open shared object file')"])
def test_doctor_with_broken_torch(tmp_path, exc):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(f"raise {exc}\n")
    out = run(None, "-m", "ilmlip.doctor", "--json", "--no-devices", path=[tmp_path])
    assert out.returncode == 0, out.stderr
    info = json.loads(out.stdout)
    assert "unusable" in info["versions"]["torch"] and type(eval(exc)).__name__ in info["versions"]["torch"]
    assert info["torch_cuda"] is False
    text = run(None, "-m", "ilmlip.doctor", "--no-devices", path=[tmp_path])
    assert text.returncode == 0 and "Packages" in text.stdout and "unusable" in text.stdout
