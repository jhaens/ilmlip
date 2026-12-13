# Training from scratch

Training builds a model from your data alone, on one GPU. If a pretrained model already covers your chemistry, [fine-tuning](guide-finetune.html) is shorter. The commands below are templates: they need your own structure files, packed first.

## Pack the data

```sh
python -m ilmlip.data dataset/ train.xyz --val val.xyz
```

This writes the `dataset/` folder that `ilmlip.train` reads. Every structure needs an energy and forces. Stress, total charge and spin are used where present. The [reference](reference.html#data) lists the names under which labels are found and the units (eV, eV/Å, eV/Å³).

## Train

```sh
python -m ilmlip.train --packed dataset/ --hparams S --epochs 100 --out runs/S
```

`--hparams` is the model size, `XS` to `XXL`. Without `--epochs` the run takes 1,000,000 steps. The defaults are the recipe of the released models. If your energies are total energies, as from CP2K, add `--scale-from forces` so the initial energy scale comes from the forces. The README's longer example adds `--zbl --loss huber --compile`.

The log prints a progress line every 600 seconds (`--progress-every`; `0` switches it off).

`--out` receives `checkpoint.pt` (the resume point), `best.pt` (the best validation epoch, by `--select-on`), `hparams.json` and `history.jsonl`.

## Resume

If a run stops, give the same command again. It continues from `runs/S/checkpoint.pt`, in the middle of the epoch if need be. `SIGTERM`, `SIGINT` and `SIGUSR2` finish the current step and write a checkpoint first.

If you change a setting that matters for the run, such as the learning rate or the number of steps, the resume warns with a list of `old -> new` values and uses the new ones. A fresh run needs a new `--out`.

## Evaluate

```sh
python -m ilmlip.evaluate runs/S/best.pt dataset/
```

This prints energy and force errors on the validation split, over all structures and per source. Several checkpoints are evaluated as a committee: each member, their mean, and how well the spread predicts the error.

## Use the result

```python
atoms.calc = load_calculator("runs/S/best.pt")
```

A trained model works like a pretrained one. Options: [data](reference.html#data), [train](reference.html#train), [evaluate](reference.html#evaluate).
