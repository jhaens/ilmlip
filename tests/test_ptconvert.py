"""docs/assets/playground/py/ptconvert.py: numpy-only .pt -> .bin, byte-identical to the torch export."""
import importlib.util
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("ptconvert", ROOT / "docs/assets/playground/py/ptconvert.py")
ptconvert = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ptconvert)

CKPT = Path("/home/jonas/model_aem_OAM_s_omat.pt")
REF = Path("/home/jonas/ptconvert-ref/model_aem_OAM_s_omat.bin")


def torch_export(ckpt, tmp_path):
    spec = importlib.util.spec_from_file_location("export_model", ROOT / "docs/wasm/export_model.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    em.export("ref", tmp_path, elements=[], checkpoint=str(ckpt))
    return (tmp_path / "ref.bin").read_bytes()


def test_refuses_foreign_globals():
    class Evil:
        def __reduce__(self):
            return (eval, ("1",))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a/data.pkl", pickle.dumps({"x": Evil()}, protocol=2))
    with pytest.raises(ValueError, match="refused"):
        ptconvert.read_checkpoint(buf.getvalue())


def test_refuses_non_checkpoints():
    with pytest.raises(ValueError):
        ptconvert.convert(b"not a zip")


@pytest.mark.skipif(not (CKPT.is_file() and REF.is_file()), reason="checkpoint or reference .bin missing")
def test_numpy_only_matches_reference_bin():
    assert ptconvert.convert(CKPT.read_bytes()) == REF.read_bytes()


@pytest.mark.skipif(not CKPT.is_file(), reason="checkpoint missing")
def test_matches_torch_export(tmp_path):
    pytest.importorskip("torch")
    assert ptconvert.convert(CKPT.read_bytes()) == torch_export(CKPT, tmp_path)


VARIANTS = {
    "plain": dict(rcut=5.0, lmax=2, lmax_feat=1, n_channels=14, n_message=12, hidden=(16,)),
    "taper_bounds": dict(rcut=5.5, lmax=2, taper=[14, 12, 12], n_message=12, hidden=(16, 16), zbl=True,
                         bound=16.0, feat_bound=8.0, zbl_switch=10.0, stress=False),
    "charge_spin": dict(lmax=2, n_channels=14, n_message=12, hidden=(16,), charge_spin=True, rcut_elem={"H": 4.0, "C": 4.0, "O": 4.5, "Fe": 5.0, "Mg": 4.2}),
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_match_torch_export(name, tmp_path):
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT))
    from ilmlip.model import ILMlip
    torch.manual_seed(0)
    species = ["H", "C", "O", "Fe", "Mg"]
    model = ILMlip(species, atomic_energies=[-1.0, -2.0, -3.0, -4.0, -5.0], **VARIANTS[name])
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
        model.feat_std.copy_(1 + torch.rand_like(model.feat_std))
        model.feat_mean.copy_(torch.randn_like(model.feat_mean))
        if model.bound:
            model.bond_rms.copy_(1 + torch.rand_like(model.bond_rms))
    hp = dict(VARIANTS[name])
    hp["hidden"] = list(hp["hidden"])
    path = tmp_path / "m.pt"
    torch.save(dict(model={k: v.float() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                    hparams=hp, species=species), path)
    assert ptconvert.convert(path.read_bytes()) == torch_export(path, tmp_path)
