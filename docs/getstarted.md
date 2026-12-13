# Get started

ILMlip is a set of pretrained interatomic potentials: give it atoms, get energy, forces and stress, and run MD or relaxations in ASE and LAMMPS. Code and models are free for noncommercial use ([PolyForm Noncommercial 1.0.0](https://github.com/jhaens/ilmlip/blob/main/LICENSE.md)). If you use them, please cite the [preprint](https://arxiv.org/abs/2611.33538) and the datasets of your model.

## Install

You need Python 3.12 or newer. The command is `pip install ilmlip`; the extra `cuda12` adds JAX for MD on an NVIDIA GPU, and without it ILMlip runs on the CPU. On a CPU the C++ engine is compiled on first use, which needs g++ 8 or newer and takes a few minutes. On a cluster without internet on the compute nodes, fetch the model once on a machine with internet (last line of the command below) and put the folder with the `.pt` files in `ILMLIP_MODELS`. Optional extras are listed in the [reference](reference.html#install). The builder gives the command for your system:

<div data-widget="install"></div>

## Run a first calculation

Build a copper crystal, displace the atoms a little and relax them with a pretrained model. The first call downloads the model (1.3 MB) and picks the engine: JAX on an NVIDIA GPU, C++ on a CPU.

```python title="first.py"
from ase.build import bulk
from ase.optimize import BFGS
from ilmlip import load_calculator

atoms = bulk("Cu", cubic=True).repeat(2)       # 32 atoms
atoms.rattle(0.05, seed=1)                     # displace every atom a little
atoms.calc = load_calculator("OAM-S-omat")

print(f"energy {atoms.get_potential_energy():.3f} eV")
print(f"largest force component {abs(atoms.get_forces()).max():.3f} eV/A")
BFGS(atoms).run(fmax=0.01)                     # relax until all forces < 0.01 eV/A
print(f"relaxed energy {atoms.get_potential_energy():.3f} eV")
```

Run `python first.py`. On a laptop CPU (Intel Core Ultra 5 125U) the output was:

```output
energy -119.256 eV
largest force component 1.055 eV/A
      Step     Time          Energy          fmax
BFGS:    0 15:30:18     -119.256034        1.316469
BFGS:    1 15:30:18     -119.438962        1.097338
BFGS:    2 15:30:18     -119.885002        0.358345
BFGS:    3 15:30:19     -119.901585        0.324262
BFGS:    4 15:30:19     -119.926375        0.222707
BFGS:    5 15:30:19     -119.944398        0.163565
BFGS:    6 15:30:19     -119.953493        0.115101
BFGS:    7 15:30:20     -119.957131        0.098967
BFGS:    8 15:30:20     -119.960451        0.086605
BFGS:    9 15:30:20     -119.963522        0.063882
BFGS:   10 15:30:20     -119.965059        0.047136
BFGS:   11 15:30:20     -119.965538        0.039102
BFGS:   12 15:30:20     -119.965816        0.029253
BFGS:   13 15:30:20     -119.966094        0.017178
BFGS:   14 15:30:20     -119.966216        0.012441
BFGS:   15 15:30:21     -119.966279        0.006606
relaxed energy -119.966 eV
```

The first call also compiles (the C++ engine on a CPU, the step on a GPU), so time your runs after a warm-up. `atoms.calc.engine` and `atoms.calc.device` show what you got; if something could not run, `load_calculator` falls back and prints a warning that says why.

## Next steps

<div class="cards">
<a class="card" href="guide-md.html"><b>Run MD</b><span>an NVT simulation with ASE</span></a>
<a class="card" href="guide-finetune.html"><b>Fine-tune</b><span>adapt a model to your own data</span></a>
<a class="card" href="models.html"><b>Choose a model</b><span>the models and what they were trained on</span></a>
</div>

To try a model without installing anything, open the [Try it page](playground.html): it runs ASE and ILMlip in your browser.

For a bug report, run `python -m ilmlip.doctor` and paste its output into the issue.
