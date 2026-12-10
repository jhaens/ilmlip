"""CI check: the installed torch, ase, vesin and jax are exactly the floors declared in pyproject.toml."""
import importlib.metadata as md
import re
import tomllib

project = tomllib.load(open("pyproject.toml", "rb"))["project"]
declared = project["dependencies"] + project["optional-dependencies"]["jax"]
floors = {}
for req in declared:
    m = re.match(r"([A-Za-z0-9_.-]+)(?:\[[^]]*\])?>=([0-9][^,;\s]*)", req)
    if m:
        floors[m[1]] = m[2]


def release(v):
    parts = [int(x) for x in v.split("+")[0].split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return parts


for name in ("torch", "ase", "vesin", "jax"):
    installed = md.version(name)
    assert release(installed) == release(floors[name]), f"{name} {installed} is not the floor {floors[name]}"
    print(f"{name} {installed} == floor {floors[name]}")
