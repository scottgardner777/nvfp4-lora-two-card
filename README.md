# nvfp4-lora-two-card

LoRA training on a 4-bit (NVFP4) **Nemotron 3.5 Super VL 120B-A12B** split across **two 96 GB workstation cards**, with a built-in check that the split model computes exactly what the unsplit model computes.

**Status: first attempt, shared early.** One training step is proven correct at three lengths. A full training run and its exam result are not in here yet. Treat it as a working recipe and a list of traps, not a finished tool.

## Why this exists

NVIDIA's published LoRA recipe for this model assumes eight data-centre cards. [nvfp4-lora-spark](https://github.com/NvMayMay/nvfp4-lora-spark) trains adapters directly on the 4-bit weights, on one device. On one 96 GB card the 120B model loads and takes a step at 1,024 tokens, then runs out of memory at 2,048. We wanted 3,072.

This repository is a launcher that wraps that trainer, unchanged, and splits the model across two cards.

## Measured

2 x RTX PRO 6000 Blackwell (96 GB each, PCIe 5.0 x8 each), official NVFP4 checkpoint (75 GB), LoRA rank 16 on the attention projections, batch 1, one forward and backward pass on a fixed synthetic batch, split at layer 44 of 88.

| Max length | One card | Two cards: loss | Peak card 0 | Peak card 1 | Parity difference |
|---|---|---|---|---|---|
| 1,024 | loss 13.9728, peak 89.2 GiB | 13.9728 | 54.2 GiB | 51.7 GiB | 0 |
| 2,048 | out of memory | 13.9309 | 71.7 GiB | 68.7 GiB | 0 |
| 3,072 | out of memory | 13.9088 | 89.2 GiB | 85.6 GiB | 0 |

Parity = the loss of one fixed 1,024-token batch computed with the whole model on one card, then again after the split, in the same process. One-card 13.981654, split 13.981654.

Model load takes about nine minutes. The Mamba layers run on the transformers fallback path here (`mamba_ssm` not installed), so the memory and time figures are pessimistic.

## Two silent faults you will hit

Neither raises an error. Both give you a model that trains on wrong numbers.

**1. Direct card-to-card copies arrive corrupted (AMD board, IOMMU in translated mode).** `tensor.to("cuda:1")` from `cuda:0` came back as zeros or stale data, 100 % of elements wrong, while copies through host memory were exact. Booting the kernel with `iommu=pt` fixed it. `plumbing_check.py` tests for it in under a minute. Run it first.

**2. Triton kernels launch on the current device, not the device of their tensors.** The trainer unpacks 4-bit weights with Triton kernels. With the model on one card, current device and tensor device are the same. After a split, layers on `cuda:1` were unpacked by a kernel launched on `cuda:0`. Same batch, same weights: loss 13.98 on one card, 11.78 after the split, and a different wrong answer on each run. The launcher wraps each kernel call in `torch.cuda.device(<the weights' device>)`. After that the difference is zero.

A third, smaller one: do not run a forward in `eval()` mode on a card that is nearly full. In eval mode the trainer's 4-bit layers keep an unpacked copy of their weights, which fills the card whatever the input length. The parity check therefore runs in train mode with gradients off and dropout held off.

## Use

```bash
git clone https://github.com/NvMayMay/nvfp4-lora-spark        # tested at commit 4c0c007
pip install -e nvfp4-lora-spark                                 # plus torch, transformers, peft, triton

python plumbing_check.py                                        # must exit 0 before anything else

NVFP4_TRAINER=nvfp4-lora-spark/scripts/train_nvfp4_lora.py SPLIT_AT=44 PARITY_TOKENS=1024 \
python split_launcher.py \
  --model-dir /path/to/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --family-config configs/nemotron_super_vl_120b.json \
  --train-target text --target-modules q_proj,k_proj,v_proj,o_proj \
  --lora-r 16 --lora-alpha 32 --batch-size 1 --max-length 3072 \
  --output-dir out --dry-run
```

Everything after `split_launcher.py` is the upstream trainer's own arguments. Drop `--dry-run` and add `--train-file` for a real run. `SPLIT_AT=0` runs the same code on one card. Read the `PARITY` line in the output: if the two losses differ, stop.

Tested with torch 2.14.1 (CUDA 13.0), transformers 5.8.1, peft 0.19.1.

## What is in here

| File | What it does |
|---|---|
| `split_launcher.py` | The split, the expert shim, the Triton device pin, the parity check, batch fingerprints, per-card peak memory |
| `plumbing_check.py` | Copy integrity, gradient flow and hop timing between two cards, no model needed |
| `configs/nemotron_super_vl_120b.json` | Family config for the trainer: how this checkpoint's keys map to the transformers model, text-only |

## Limits

- One model, one checkpoint, one pair of cards. Other NVFP4 families will need their own shim or none.
- The split point is fixed by hand. 3,072 tokens leaves about 6 GiB on card 0.
- Adapter round trip to a served model is not tested yet.
- No claim yet that an adapter trained this way improves on the stock model. That result will be reported whichever way it comes out.

## Licence and credit

Apache 2.0. The trainer is [nvfp4-lora-spark](https://github.com/NvMayMay/nvfp4-lora-spark) by NvMayMay; this launcher loads it at run time and copies none of it. The model is NVIDIA's; check its licence for your use.
