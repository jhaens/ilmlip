"""A short report of this installation and machine, for bug reports and for "why is it slow":
versions, hardware, the engine load_calculator would pick, the CPU engine build, model folders.

    python -m ilmlip.doctor
    python -m ilmlip.doctor --json > doctor.json
    python -m ilmlip.doctor --no-devices

Nothing is downloaded or loaded and no engine is built; the compiler is only run for its version and
to test one flag on empty input.  The JAX devices are listed by starting JAX; --no-devices leaves that
out.

The report is meant to be pasted into a public issue.  It holds package versions, the CPU model, thread
and RAM counts, GPU names and drivers, the engine that would be chosen, paths, and the values of
OMP_NUM_THREADS, CXX, CUDA_VISIBLE_DEVICES, WANDB_MODE, XLA_PYTHON_CLIENT_* and ILMLIP_*.  The home
directory in paths and values is written as ~.  There is no host name or IP address.  A user name that
appears outside the home directory, for example in /scratch/<user>, is not masked.
"""
import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import ilmlip

PACKAGES = ("torch", "jax", "jaxlib", "ase", "numpy", "vesin", "scipy")
EXTRAS = ("cuequivariance", "cuequivariance-torch", "cuequivariance-jax", "cuequivariance-ops-torch-cu12",
          "cuequivariance-ops-jax-cu12", "wandb", "mlflow", "dftd3", "ipi")
ENV = ("OMP_NUM_THREADS", "CXX", "CUDA_VISIBLE_DEVICES", "WANDB_MODE", "XLA_PYTHON_CLIENT_PREALLOCATE",
       "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_ALLOCATOR")


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}"


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.split(":", 1)[0].strip() in ("model name", "Model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def ram_gib():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def threads():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        return max(1, int(os.environ["OMP_NUM_THREADS"].split(",")[0])), n
    except (KeyError, ValueError):
        return n, n


def gpus():
    """The GPUs nvidia-smi lists: [] without nvidia-smi or on any failure."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line.strip()]
    return [{"name": r[0], "memory": r[1], "driver": r[2]} for r in rows if out.returncode == 0 and len(r) == 3]


def jax_devices():
    try:
        import jax
        return {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
                "gpu": any(d.platform == "gpu" for d in jax.devices())}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"}


def cpu_engine():
    try:
        from . import cpu
    except Exception as exc:
        return {"compiler": None, "error": f"ilmlip.cpu not importable: {type(exc).__name__}", "build_dir": "unknown"}
    try:
        cxx, _, ver, so = cpu.engine_path()
    except Exception as exc:
        return {"compiler": None, "error": str(exc).splitlines()[0], "build_dir": str(cpu.build_dir())}
    return {"compiler": f"{cxx} ({ver})", "build_dir": str(so.parent), "compiled": so.exists()}


def fused(jax):
    if "gpu" in jax and jax["gpu"]:
        from . import jax_md
        return jax_md.fused_unavailable()
    return "JAX has no GPU backend" if "gpu" in jax else "JAX devices not checked"


def models():
    from . import pretrained
    found = [n for n in pretrained.FILES if pretrained.find(n)]
    return {"folders": [str(d) for d in pretrained.folders()], "found": len(found), "known": len(pretrained.FILES)}


def pick_engine(info):
    """The engine and device load_calculator(device="auto") takes, in its order of preference."""
    jax = info["jax"]
    if jax.get("gpu"):
        return "jax on cuda", "JAX sees a GPU"
    if info["torch_cuda"]:
        return "torch on cuda", "PyTorch sees a GPU, JAX does not"
    if info["cpu_engine"].get("compiler"):
        return "cpp on cpu", "no usable GPU; a C++ compiler is found"
    if info["versions"]["jax"]:
        return "jax on cpu", "no usable GPU, no C++ compiler"
    return "torch on cpu", "no usable GPU, no C++ compiler, no JAX"


def hints(info):
    out, v, g, jx = [], info["versions"], info["gpus"], info["jax"]
    if sys.version_info < (3, 12):
        out.append(f"Python {platform.python_version()} is older than the 3.12 ilmlip requires.")
    if g and not v["jax"]:
        out.append('A GPU is present but JAX is not installed: pip install "ilmlip[cuda12]"')
    elif g and info["devices_checked"] and "error" not in jx and not jx["gpu"]:
        out.append('A GPU is present but JAX runs on the CPU only: pip install "ilmlip[cuda12]" '
                   "(the JAX engine and fused kernels need it)")
    elif g and "error" in jx:
        out.append(f"JAX failed to start ({jx['error']}); the GPU engines are unavailable.")
    if jx.get("gpu") and info["fused"]:
        out.append(f"Fused GPU kernels are unavailable ({info['fused']}): the XLA kernels run instead. "
                   'pip install "ilmlip[fused]"')
    ce = info["cpu_engine"]
    if not ce.get("compiler"):
        out.append("No C++ compiler: the CPU engine cannot be built and CPU runs use JAX or PyTorch, "
                   "which are slower. Install g++ or set CXX.")
    elif not ce["compiled"] and not jx.get("gpu"):
        out.append("The CPU engine is not built yet: the first calculator on the CPU compiles it "
                   "(a few minutes).")
    t, n = info["threads"]["used"], info["threads"]["available"]
    if "OMP_NUM_THREADS" in os.environ and t < n:
        out.append(f"OMP_NUM_THREADS limits the CPU engine to {t} of {n} cores.")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" and g:
        out.append("CUDA_VISIBLE_DEVICES is empty: no GPU is visible to ilmlip.")
    if not info["models"]["found"]:
        out.append("No pretrained model is on this machine: the first load_calculator downloads one "
                   "(python -m ilmlip.pretrained OAM-S-omat), or set ILMLIP_MODELS.")
    return out


def tilde(obj):
    """obj with the home directory in every string replaced by ~."""
    home = str(Path.home())
    if isinstance(obj, str):
        return re.sub(re.escape(home) + r"(?![\w.-])", "~", obj) if home.strip("/") else obj
    if isinstance(obj, dict):
        return {k: tilde(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [tilde(v) for v in obj]
    return obj


def report(devices=True):
    jax = jax_devices() if devices and version("jax") else {}
    torch_error = None
    try:
        import torch
        torch_cuda = torch.cuda.is_available()
    except Exception as exc:
        torch_cuda = False
        torch_error = f"unusable: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
    used, avail = threads()
    root = Path(ilmlip.__file__).resolve().parent
    info = {
        "ilmlip": {"version": ilmlip.__version__, "location": str(root),
                   "install": "site-packages" if "site-packages" in root.parts else "source tree"},
        "python": platform.python_version(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "versions": {n: version(n) for n in PACKAGES + EXTRAS},
        "cpu": cpu_model(),
        "threads": {"used": used, "available": avail},
        "ram_gib": ram_gib(),
        "gpus": gpus(),
        "torch_cuda": torch_cuda,
        "devices_checked": devices,
        "jax": jax,
        "cpu_engine": cpu_engine(),
        "dtype": "tf32 (float32, TF32 matrix products on NVIDIA GPUs); float64 for models trained in float64",
        "env": {k: v for k, v in os.environ.items() if k in ENV or k.startswith("ILMLIP_")},
        "models": models(),
    }
    if torch_error:
        info["versions"]["torch"] = f"{info['versions']['torch']} ({torch_error})"
    info["fused"] = fused(jax) if jax else None
    info["engine"], info["engine_reason"] = pick_engine(info)
    info["hints"] = hints(info)
    return tilde(info)


def show(info):
    ver = lambda n: info["versions"][n] or "not installed"
    jx, ce, m = info["jax"], info["cpu_engine"], info["models"]
    il = info["ilmlip"]
    lines = [f"ilmlip {il['version']}  {il['location']}  [{il['install']}]",
             f"Python {info['python']}  {info['os']}  {info['machine']}", "", "Packages"]
    lines += [f"  {n}: {ver(n)}" for n in PACKAGES]
    lines += [f"  {n}: {ver(n)}" for n in EXTRAS]
    t = info["threads"]
    lines += ["", "Hardware", f"  CPU: {info['cpu']}", f"  CPU engine threads: {t['used']} (of {t['available']} cores)",
              f"  RAM: {info['ram_gib']} GiB"]
    lines += [f"  GPU: {g['name']}, {g['memory']}, driver {g['driver']}" for g in info["gpus"]] or ["  GPU: none found by nvidia-smi"]
    lines.append(f"  PyTorch CUDA: {'yes' if info['torch_cuda'] else 'no'}")
    if not info["devices_checked"]:
        lines.append("  JAX devices: not checked")
    elif not jx:
        lines.append("  JAX devices: JAX not installed")
    elif "error" in jx:
        lines.append(f"  JAX devices: {jx['error']}")
    else:
        lines.append(f"  JAX: {jx['backend']}, {', '.join(jx['devices'])}")
    lines += ["", "ilmlip", f"  engine with device=auto: {info['engine']} ({info['engine_reason']})"]
    lines.append("  C++ compiler: " + (ce["compiler"] or f"none ({ce['error']})"))
    lines.append(f"  CPU engine build dir: {ce['build_dir']}" + ("" if "compiled" not in ce else
                 ", compiled engine for this CPU: " + ("yes" if ce["compiled"] else "no")))
    if info["fused"] is not None or jx.get("gpu"):
        lines.append("  fused GPU kernels: " + ("available" if info["fused"] is None else f"unavailable ({info['fused']})"))
    lines.append(f"  dtype=\"auto\": {info['dtype']}")
    lines.append(f"  models: {m['found']} of {m['known']} files found in " + ", ".join(m["folders"]))
    lines.append("  environment: " + (", ".join(f"{k}={v}" for k, v in info["env"].items()) or "no relevant variables set"))
    if info["hints"]:
        lines += ["", "Hints"] + [f"  - {h}" for h in info["hints"]]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ilmlip.doctor", description=__doc__.split("\n\n")[0])
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--devices", action=argparse.BooleanOptionalAction, default=True,
                   help="start JAX to list its devices")
    args = p.parse_args(argv)
    info = report(args.devices)
    print(json.dumps(info, indent=1) if args.json else show(info))
    return info


if __name__ == "__main__":
    main()
