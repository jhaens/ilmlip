"""ILMlip"""
import importlib

__version__ = "1.0.0"
__all__ = ["ILMlip", "fold_charge_spin", "load", "load_calculator"]

_LAZY = {"ILMlip": "model", "fold_charge_spin": "model", "load": "model", "load_calculator": "calculator"}


def __getattr__(name):
    # PEP 562: importing the package must not import torch; the first access to a public name does
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return importlib.import_module(f".{name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted(set(globals()) | set(__all__))
