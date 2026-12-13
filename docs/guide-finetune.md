# Fine-tuning

Fine-tuning trains a pretrained model a little further on your own reference calculations, the quickest way to a model that is accurate for one material or chemical system. You need structures with energies and forces; the result is a `model.pt` that loads in every calculator.

## The basic command

```sh
python -m ilmlip.finetune --foundation OAM-S-omat --train train.xyz --test test.xyz \
    --out naive
```

`--train` is a structure file with energies and forces ([how labels are found](reference.html#data)). `--test` is optional. It is evaluated before and after training and does not choose the epoch. Ten percent of the training frames are held out for validation unless you give `--valid`. The best epoch by validation loss is saved as `naive/model.pt`.

Use the result like any model:

```python
atoms.calc = load_calculator("naive/model.pt")
```

> **Example** `examples/lisi/` holds 10 frames of Li13Si4 (`train.xyz`) and 20 frames of another trajectory (`test.xyz`). Run the command above from that folder.

## Four ways to train

`--mode` chooses what changes.

| mode | what happens |
|---|---|
| `naive` (default) | every weight trains |
| `lora` | the foundation's weights stay frozen; small low-rank updates train and are merged into the weights when the model is saved |
| `multihead` | one readout per `--train` file on the shared descriptor, plus one trained on replay structures labelled by the foundation |
| `scratch` | the same architecture with random weights, as a baseline that shows what the foundation contributes |

```sh
python -m ilmlip.finetune --foundation OAM-S-omat --train train.xyz --out lora \
    --mode lora
python -m ilmlip.finetune --foundation OAM-S-omat --train a.xyz b.xyz --out multi \
    --mode multihead
```

> **Note** Multihead downloads about 600 MB of MPtrj frames for the replay head, once. Give `--replay` a local folder or file to avoid this; the [reference](reference.html#finetune-prepare-replay) describes `prepare-replay`.

## Averaging several fine-tunes (WiSE)

```sh
python -m ilmlip.finetune --foundation OAM-S-omat --train train.xyz --test test.xyz \
    --wise 4 --wise-parallel 2
```

This trains four naive fine-tunes that differ only in the order of the batches, two at a time, and saves the average of their weights as `model.pt`. The members are in `member_00`, `member_01` and so on. Run the command again after an interruption to finish the missing members.

## Defaults worth knowing

- The energy offsets (E0) are estimated: the foundation's values plus a per-element correction fitted to your energies. `--e0s` changes this.
- The force loss weighs ten times the energy loss (`--w-forces 10`). The default is 200 epochs with Adam.
- The output folder must not already hold a `model.pt`. To continue an earlier fine-tune, pass `--init earlier/model.pt` with a new `--out`.
- `SIGTERM` and `SIGUSR2` stop the run at the next batch and save the best model so far; `summary.json` then has `"interrupted": true`. `SIGUSR2` is LSF's warning before the run limit.
- `--track wandb` or `--track mlflow` sends the curves to a tracker ([live tracking](reference.html#live-tracking)).

To choose which frames to label, [select them by committee spread](guide-uncertainty.html).

All options are in the [reference](reference.html#finetune); the [command builder](builder.html#finetune) assembles the command for you.
