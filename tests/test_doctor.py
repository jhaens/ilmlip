import importlib.metadata
import json
import shutil

import pytest

from ilmlip import doctor

KEYS = ("ilmlip", "python", "os", "machine", "versions", "cpu", "threads", "ram_gib", "gpus", "jax",
        "cpu_engine", "engine", "models", "env", "hints")


def test_report_sections():
    info = doctor.report(devices=False)
    assert set(KEYS) <= set(info)
    assert info["versions"]["numpy"] and info["versions"]["torch"]
    assert info["engine"].split()[0] in ("jax", "torch", "cpp")
    text = doctor.show(info)
    for head in ("Packages", "Hardware", "ilmlip"):
        assert head in text


def test_json(capsys):
    doctor.main(["--json", "--no-devices"])
    data = json.loads(capsys.readouterr().out)
    assert set(KEYS) <= set(data)


def test_missing_package(monkeypatch, capsys):
    def gone(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(importlib.metadata, "version", gone)
    info = doctor.report(devices=True)
    assert set(info["versions"].values()) == {None}
    assert info["jax"] == {}
    doctor.main(["--no-devices"])
    assert "not installed" in capsys.readouterr().out


def test_no_nvidia_smi(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    assert doctor.gpus() == []
    assert doctor.report(devices=False)["gpus"] == []


def test_bad_argument():
    with pytest.raises(SystemExit) as exc:
        doctor.main(["--nonsense"])
    assert exc.value.code == 2


def test_home_directory_is_masked(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setenv("ILMLIP_BUILD", "/home/someone/build")
    monkeypatch.setenv("ILMLIP_MODELS", "/home/someone/models:/data/models")
    monkeypatch.setenv("CXX", "/home/someone/bin/g++")
    info = doctor.report(devices=False)
    text = json.dumps(info) + doctor.show(info)
    assert "/home/someone" not in text
    assert info["env"]["ILMLIP_BUILD"] == "~/build"
    assert info["env"]["CXX"] == "~/bin/g++"
    assert "~/models" in info["models"]["folders"] and "/data/models" in info["models"]["folders"]
    assert doctor.tilde("/home/someone2/x") == "/home/someone2/x"
