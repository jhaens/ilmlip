# Examples

| Folder | What it shows | Runs on |
|---|---|---|
| [lisi/](lisi) | fine-tuning in the four ways, then molecular dynamics | laptop CPU |
| [hessian/](hessian) | vibrations from the analytic Hessian | laptop CPU |
| [neb/](neb) | reaction paths: a vacancy hop in Cu and the inversion of NH3 with NEB | laptop CPU |
| [uncertainty/](uncertainty) | committee spread: flag MD frames, pick frames to fine-tune on | laptop CPU |
| [lockstep/](lockstep) | several MDs in one process, one model call per step for all | GPU |
| [ipi/](ipi) | path-integral MD with i-PI, all beads in one model call | GPU |

## Fine-tuning and MD: lisi/

10 AIMD frames of [Li13Si4](http://doi.org/10.1107/s1600536813029759) (`train.xyz`, 204 atoms) and 20 frames of another trajectory
(`test.xyz`).

```sh
cd lisi
sh finetune.sh      # naive, LoRA, scratch, multihead; each log compares test.xyz before and after
python md.py        # 1000 steps of NVT at 300 K with the foundation model (or a fine-tuned one)
```

Each log prints the errors on `test.xyz` before and after the fine-tune.

## Hessian: hessian/

```sh
cd hessian
python hessian_nh3.py
```

Ammonia at its minimum and at the planar transition state of its inversion: the vibrational modes
(one imaginary at the transition state) and the inversion barrier.

## Reaction paths: neb/

```sh
cd neb
python cu_vacancy.py      # vacancy hop in Cu (OAM-S-omat), ~8 s
python check_saddle.py    # forces and Hessian modes at the saddle
python nh3_inversion.py   # NH3 umbrella inversion (OMOL-S)
```

NEB and climbing-image NEB with ASE; see the [guide](https://jhaens.github.io/ilmlip/guide-neb.html).

## Several MDs on one GPU: lockstep/

Water at 300, 400 and 500 K, and water with one and two KOH at 300 K (Bussi, 0.5 fs, 10 ps): five MDs share one model, and each step is one model call for all five.

```sh
cd lockstep
python md.py        # the RUNS list holds the structures and temperatures
```

Each MD is a plain ASE function `md(calc, run)`; `imap(model, md, RUNS)` runs it for every entry in a process of its own and yields the results as the runs finish. See the [guide](https://jhaens.github.io/ilmlip/guide-lockstep.html) for the speed-up (S model, B200, 96-atom water: 16 MDs at 1.47 ms per step in lockstep against 5.86 ms as processes).

## Path integrals with i-PI: ipi/

```sh
pip install "ipi>=3.3"
cd ipi
i-pi pimd.xml       # 64 water molecules, 32 beads, 300 K
```

i-PI hands the model all 32 beads at once (`<batch_size>`), and the driver ([driver.py](ipi/driver.py), which loads `ilmlip.ipi`) evaluates them in one call on the GPU. The options of `pimd.xml`, and how to run the driver as a separate process, are in the [guide](https://jhaens.github.io/ilmlip/guide-ipi.html).

## Committee spread: uncertainty/

```sh
cd uncertainty
python spread.py          # energy_std and max_force_dev of OAM-L-omat-committee
python flag_md.py         # short MD, flags frames above a threshold
python select_frames.py   # the frames with the largest spread, to label
```

See the [guide](https://jhaens.github.io/ilmlip/guide-uncertainty.html).
