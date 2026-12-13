<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://jhaens.github.io/ilmlip/assets/logo-white.svg">
    <img src="https://jhaens.github.io/ilmlip/assets/logo-black.svg" alt="ILMlip logo" width="180">
  </picture>
</p>

<p align="center">
  Fast universal interatomic potentials, pretrained on large datasets<br> and fine-tunable on material specific data.
</p>

<p align="center">
  <a href="https://jhaens.github.io/ilmlip/playground.html"><img src="https://jhaens.github.io/ilmlip/assets/badge-try.svg" alt="Try it in your browser" height="34"></a>
</p>

<p align="center">
  <a href="https://jhaens.github.io/ilmlip/getstarted.html">Get started</a> ·
  <a href="https://jhaens.github.io/ilmlip/models.html">Models</a> ·
  <a href="https://jhaens.github.io/ilmlip/guides.html">Guides</a> ·
  <a href="https://jhaens.github.io/ilmlip/performance.html">Performance</a> ·
  <a href="https://jhaens.github.io/ilmlip/builder.html">Command builder</a> ·
  <a href="https://jhaens.github.io/ilmlip/reference.html">API and CLI</a>
</p>

<table align="center" width="812">
<tr>
<td align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="https://jhaens.github.io/ilmlip/assets/speed-gpu-dark.svg"><img src="https://jhaens.github.io/ilmlip/assets/speed-gpu-light.svg" alt="MD speed against system size on one NVIDIA B200" width="380"></picture></td>
<td align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="https://jhaens.github.io/ilmlip/assets/speed-cpu-dark.svg"><img src="https://jhaens.github.io/ilmlip/assets/speed-cpu-light.svg" alt="MD speed against system size on a laptop, 2 cores" width="380"></picture></td>
</tr>
<tr>
<td colspan="2" align="center"><sub>Molecular dynamics of fcc Cu through ASE. GPU: the lines end where the B200's 183 GB run out; DPA-4.1C and DPA-4.1 are the Air-OAM models. CPU: two performance cores of an Intel Core Ultra 5 125U.</sub></td>
</tr>
</table>

## Features

- **Pretrained models** in sizes XS to XXL: inorganic materials (OMat24, sAlex, MPtrj; MatPES at PBE and r2SCAN), molecules with charge and spin (OMol25), solid acids (SOLID-ACID-0).
- **Molecular dynamics** in ASE (JAX on a GPU, a C++ engine on a CPU) and in LAMMPS.
- **Fine-tuning**: all weights, LoRA, multi-head with replay, weight averages (WiSE).
- **Training** from scratch on one GPU.
- `OAM-S-mpa`, with only 300k parameters, is the best model on Matbench Discovery at its size (F1 0.793).

## Install

Python 3.12 or newer.

```sh
pip install ilmlip              # CPU: MD (C++ engine, needs g++ on Linux), fine-tuning
pip install "ilmlip[cuda12]"    # NVIDIA GPU: MD with JAX and the CUDA 12 plugin
```

Laptop, GPU and cluster: [Get started](https://jhaens.github.io/ilmlip/getstarted.html).

## Use a model

```python
from ase.build import bulk
from ilmlip import load_calculator

atoms = bulk("Cu", cubic=True).repeat(2)
atoms.calc = load_calculator("OAM-S-omat")      # first call downloads the model
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

The calculator works with any ASE integrator or optimiser. The [guides](https://jhaens.github.io/ilmlip/guides.html) cover MD, fine-tuning, training, LAMMPS and more.

## Fine-tuning

```sh
python -m ilmlip.finetune --foundation OAM-S-omat --train data.xyz
```

## Training

```sh
python -m ilmlip.data dataset/ train.xyz --val val.xyz
python -m ilmlip.train --packed dataset/ --hparams S --zbl --loss huber \
    --scale-from forces --epochs 100 --compile --out runs/S
```

More in [examples](https://github.com/jhaens/ilmlip/tree/main/examples).

## Citation

If you use ILMlip, please cite the following [preprint](https://arxiv.org/abs/2611.33538)

```bibtex
@unpublished{ilmlip,
  title={{ILMlip}: fast and universal interatomic potentials},
  author={J. H{\"a}nseroth and C. Dre{\ss}ler},
  year={2026},
  eprint = {2611.33538},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.33538}
}
```

and the datasets of the model you use; all references are in [references.bib](https://jhaens.github.io/ilmlip/assets/references.bib).

## License

Code and model files are free for noncommercial use under the [PolyForm Noncommercial License 1.0.0](https://github.com/jhaens/ilmlip/blob/main/LICENSE.md). For commercial use, please contact Jonas Hänseroth. The training data keep their own licences ([models](https://jhaens.github.io/ilmlip/models.html#licence)).
