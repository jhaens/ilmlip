"""Every test file runs in some lane of the tests workflow."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow file (sdist)")
def test_every_test_file_has_a_lane():
    lanes = yaml.safe_load(WORKFLOW.read_text())["jobs"]["lanes"]["strategy"]["matrix"]["include"]
    assigned = [f for lane in lanes for f in lane["files"].split()]
    assert len(assigned) == len(set(assigned)), "a test file is in two lanes"
    on_disk = sorted(f"tests/{p.name}" for p in (ROOT / "tests").glob("test_*.py"))
    assert sorted(assigned) == on_disk


def test_dev_group_jax_matches_test_extra():
    tomllib = pytest.importorskip("tomllib")
    path = ROOT / "pyproject.toml"
    if not path.is_file():
        pytest.skip("no pyproject.toml")
    cfg = tomllib.loads(path.read_text())

    def jax_spec(reqs):
        return [r for r in reqs if r.replace(" ", "").startswith("jax>")]

    dev = jax_spec(cfg["dependency-groups"]["dev"])
    test = jax_spec(cfg["project"]["optional-dependencies"]["test"])
    assert dev and dev == test
