# Choose a model

Every model is loaded by its name. Answer a few questions and the picker gives a name and the line to load it; the table below lists all of them.

<div data-widget="model-picker"><p>The picker needs JavaScript. Use the <a href="#all-models">table below</a>.</p></div>

`ilmlip.pretrained.names()` lists every name; names are case-insensitive. A model that is not on this machine is downloaded once into `~/.cache/ilmlip/models` (from `ILMLIP_REPO`, see [reference](reference.html#ilmlippretrained)). To use your own data, fine-tune one of these ([command builder](builder.html#finetune)).

## All models

| models | sizes | trained on | level of theory |
|---|---|---|---|
| `OAM-<size>-omat` | XS S M L XL XXL | OMat24, sAlex and MPtrj (OAM); last stage OMat24 | PBE and PBE+U, OMat24's settings |
| `OAM-<size>-mpa` | XS S M L XL XXL | OAM; last stage MPtrj and sAlex | PBE and PBE+U, Materials Project energies |
| `MATPES-PBE-<size>` | XS S M L XL XXL | MatPES (PBE) | PBE without +U, VASP |
| `MATPES-r2SCAN-<size>` | XS S M L XL XXL | MatPES (r2SCAN) | r2SCAN, VASP |
| `OMOL-<size>` | XS S M L XL | OMol25; total charge and spin multiplicity are inputs | ωB97M-V/def2-TZVPD |
| `SOLIDACID-<size>` | S M L | SOLID-ACID-0 | PBE-D3 (CP2K) |

OMOL and SOLIDACID were trained without stresses: no stress, NPT or cell relaxation with them. All other models give a stress.
The references of the data are [below](#training-data-and-citations).

**WiSE models.** `OAM-L-mpa-WiSE10`, `OAM-L-omat-WiSE10` and `OAM-XXL-mpa-WiSE10` are the weight average of ten runs of the
last training stage that differ only in the order of their batches. They cost as much to run as one
model.

**OAM-S30-mpa.** The size S trained longer, 30 + 15 epochs instead of the 8 + 10 of `OAM-S-mpa`: a little more
accurate on Matbench Discovery, at the same cost to run.

**Committees.** `OAM-L-omat-committee` and `OAM-L-mpa-committee` are five models of one kind that differ only in their random seed (the model
and `<model>-seed1` … `-seed4`). They return the mean, and the spread in `calc.results`
(`energy_std`, `force_dev`, `max_force_dev`).

## Sizes

| size | parameters | file | descriptor | readout layers | cutoff |
|---|---|---|---|---|---|
| XS | 140,456 | 0.6 MB | harmonics l ≤ 2 in the first layer's pair products, l ≤ 1 elsewhere | 1 × 256 | per element, 4–6 Å |
| S | 300,612 | 1.3 MB | as XS, more channels | 3 × 256 | per element, 4–6 Å |
| M | 849,732 | 3.5 MB | as S | 3 × 512 | per element, 4–6 Å |
| L | 963,587 | 3.9 MB | l ≤ 2 in the features | 3 × 512 | per element, 4–6 Å |
| XL | 6,953,980 | 27.9 MB | l ≤ 3 in the pair products, l ≤ 2 in features and messages | 3 × 1024 | 6 Å |
| XXL | 27,822,308 | 111 MB | l ≤ 3 throughout | 3 × 2048 | 6 Å |

## Training data and citations

### Citing ILMlip

If you use ILMlip, please cite the [preprint](https://arxiv.org/abs/2611.33538) and the data of the model you use.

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

All references of this page as BibTeX: [references.bib](assets/references.bib).

### Datasets

**OMat24.** L. Barroso-Luque et al., *The Open Materials 2024 (OMat24) inorganic materials dataset
and models*, Nat. Comput. Sci. 6, 642 (2026),
[doi:10.1038/s43588-026-00996-w](https://doi.org/10.1038/s43588-026-00996-w).
[Data](https://huggingface.co/datasets/facebook/OMAT24), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**sAlex**, the subsample of Alexandria released with OMat24 (same reference). Alexandria:
J. Schmidt et al., *Machine-Learning-Assisted Determination of the Global Zero-Temperature Phase
Diagram of Materials*, Adv. Mater. 35, 2210788 (2023),
[doi:10.1002/adma.202210788](https://doi.org/10.1002/adma.202210788); J. Phys. Mater. 9, 025014 (2026),
[doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**MPtrj.** B. Deng et al., *CHGNet as a pretrained universal neural network potential for
charge-informed atomistic modelling*, Nat. Mach. Intell. 5, 1031 (2023),
[doi:10.1038/s42256-023-00716-3](https://doi.org/10.1038/s42256-023-00716-3).
[Data](https://doi.org/10.6084/m9.figshare.23713842), MIT; from the Materials Project: A. Jain et al.,
APL Mater. 1, 011002 (2013), [doi:10.1063/1.4812323](https://doi.org/10.1063/1.4812323);
S. P. Ong et al., Comput. Mater. Sci. 97, 209 (2015),
[doi:10.1016/j.commatsci.2014.10.037](https://doi.org/10.1016/j.commatsci.2014.10.037).
Materials Project [terms of use](https://next-gen.materialsproject.org/about/terms).

**MatPES.** A. D. Kaplan, R. Liu, J. Qi, T. W. Ko, B. Deng, J. Riebesell, G. Ceder, K. A. Persson,
S. P. Ong, *A Foundational Potential Energy Surface Dataset for Materials*,
[arXiv:2503.04070](https://arxiv.org/abs/2503.04070) (2025).
[Data](https://huggingface.co/datasets/materialyze/matpes) (version 2025.2),
[BSD-3-Clause](https://github.com/materialyzeai/matpes/blob/main/LICENSE), Copyright (c) 2022, Materialyze.AI lab.

**OMol25.** D. S. Levine et al., *The Open Molecules 2025 (OMol25) Dataset, Evaluations, and
Models*, [arXiv:2505.08762](https://arxiv.org/abs/2505.08762) (2026).
[Data](https://huggingface.co/facebook/OMol25), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**SOLID-ACID-0.** J. Hänseroth, R. A. von Stackelberg, C. Dreßler, *Enabling Domain-Specific
Atomistic Models: A Machine Learning Potential for the Solid Acid Family*,
[arXiv:2609.38531](https://arxiv.org/abs/2609.38531) (2026); J. Hänseroth et al.,
*High-throughput screening and mechanistic insights into solid acid proton conductors*,
Commun. Mater. 7, 222 (2026), [doi:10.1038/s43246-026-01338-z](https://doi.org/10.1038/s43246-026-01338-z).
[Data](https://huggingface.co/datasets/jhaens/solidacid-0_model_dataset), MIT.

**Matbench Discovery**, the benchmark the `-mpa` models are made for: J. Riebesell et al.,
Nat. Mach. Intell. 7, 836 (2025), [doi:10.1038/s42256-025-01055-1](https://doi.org/10.1038/s42256-025-01055-1).

## Licence

The model files are free for noncommercial use under the same
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
as the code; commercial use needs a separate licence. This covers the model files only: the
datasets above keep their own licences. The models were fitted to subsets of these data (the
splits, filters and energy references are described in the paper) and contain fitted parameters,
not the data. They were trained from random initial weights, not from the published checkpoints of
OMat24, OMol25 or MatPES, and are not endorsed by the authors of these datasets, Meta or the
Materials Project. Provided as is, without warranty.
