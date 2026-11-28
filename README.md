# nvfp4-lora-two-card

LoRA training on a 4-bit (NVFP4) **Nemotron 3.5 Super VL 120B-A12B** on **two 96 GB workstation cards**, with built-in checks that the model being trained computes exactly what the unmodified model computes.

**Status: third pass.** The plumbing is proven and measured, a first real training run has finished on two seeds, and the trained adapters can be served for evaluation. The evaluation itself is in progress. No exam result is in here yet, and nothing here claims that training this model beats the stock one.

## Why this exists

NVIDIA's published LoRA recipe for this model assumes eight data-centre cards. [nvfp4-lora-spark](https://github.com/NvMayMay/nvfp4-lora-spark) trains adapters directly on the 4-bit weights, on one device. On one 96 GB card the 120B model loads and takes a step at 1,024 tokens, then runs out of memory at 2,048. We wanted 3,072.

This repository is a launcher that wraps that trainer, unchanged, and adds what was needed to make it correct, fit, and fast enough to use.

## Measured

2 x RTX PRO 6000 Blackwell (96 GB each, PCIe 5.0 x8 each), Ryzen 9 9950X3D, official NVFP4 checkpoint (75 GB).

### It fits: the model split across both cards

One forward and backward pass on a fixed synthetic batch, split at layer 44 of 88.

| Max length | One card | Two cards, 32-module adapter | Two cards, 192-module adapter + bulk experts | Parity difference |
|---|---|---|---|---|
| 1,024 | works, peak 89.2 GiB | 54.2 / 51.7 GiB | 52.3 / 49.8 GiB | 0 |
| 2,048 | out of memory | 71.7 / 68.7 GiB | 69.8 / 66.8 GiB | 0 |
| 3,072 | out of memory | 89.2 / 85.6 GiB | 87.3 / 83.7 GiB | 0 |

Parity = the loss of one fixed 1,024-token batch computed with the whole model on one card, then again after the split, in the same process. They are equal to all printed digits in every row.

### It is correct: a fresh adapter changes nothing

With every adapter B matrix at zero the model must give the stock answer. As shipped, it did not.

| Configuration | FP8 layers wrapped for LoRA | Loss on the fixed batch |
|---|---|---|
| Reference: adapters on bf16 layers only | 0 | 13.968359 |
| Trainer as shipped | 32 | 13.987683 |
| Trainer as shipped | 112 | 13.962265 |
| `FP8_FP32=1` | 112 | 13.968359 |

### It is faster: 16.2 s to 3.2 s per step

Real training rows, a few hundred tokens each, batch 1.

| Change | Seconds per step | Note |
|---|---|---|
| Per-expert loop (first version) | 16.2 | One CPU thread at 100 %, cards at 90 to 200 W of 600 W |
| `BULK_EXPERTS=1` | 3.65 | Same rows, same order; equals the loop to bf16 rounding |
| + adapter widened from 32 to 192 modules | 3.2 | No slower |
| + `GRAD_CKPT=0` | 2.28 | About 12 GiB more per card at 640 tokens |
| One whole copy per card (`SPLIT_AT=0`), rows up to 512 tokens | 3.2 each | 76.9 GiB on one card; two independent runs at once |

Batching did not help: batch 4 gave 1.3 times the padded tokens per second of batch 1 and fewer examples per second, because rows are padded to the longest in the batch.

A profile before the bulk path: 72 % of step time in the per-expert loop, 37 % in gradient-checkpoint recomputation (overlapping), 23 % in 4-bit unpacking. The model has 40,960 separate packed expert matrices, each unpacked by its own kernel launch, three times a step.

### A first real run

Supervised fine-tuning, 3,428 rows of up to 896 tokens, two epochs (857 updates), rank 64 on 192 modules, one whole model copy per card, two seeds at once.

| Seed | Card | Wall time | Best held-out loss |
|---|---|---|---|
| 43 | 600 W | 7 h 25 min | 0.0063 |
| 42 | capped at 450 W for temperature | 8 h 02 min | 0.0055 |

No error, no out-of-memory, no restart. Held-out loss is on rows from the training distribution and is not an exam score. Training loss fell about five-fold at the start of the second epoch while held-out loss barely moved: the second epoch mostly memorised.

## Serving a trained adapter

`SERVE=1` makes the launcher load the model exactly as training does, apply the adapter with the trainer own loader, and answer an OpenAI-style endpoint (`serve_hook.py`). Nothing is merged or re-quantised.

```bash
SERVE=1 SERVE_ADAPTER=/path/to/run/best SERVE_PORT=8006 SPLIT_AT=0 BULK_EXPERTS=1 FP8_FP32=1 BULK_STAGING=cpu NVFP4_TRAINER=nvfp4-lora-spark/scripts/train_nvfp4_lora.py python split_launcher.py --model-dir /path/to/checkpoint --family-config configs/nemotron_super_vl_120b.json   --train-target text --target-modules in_proj,out_proj,q_proj,k_proj,v_proj,o_proj,fc1_latent_proj,fc2_latent_proj   --lora-r 64 --lora-alpha 128 --output-dir out --dry-run
python smoke_client.py --url http://127.0.0.1:8006 --rows val.jsonl --n 20
```

The target modules and rank must match the adapter. Measured: about 2.7 s per request on prompts of a few hundred tokens, about 4.5 s on an evaluation set with longer dossiers. On 20 held-out rows a trained adapter loaded with 192 of 192 matrices non-zero and answered differently from the stock model on 13.

Three things that bit us while evaluating:

- **The think block.** The trainer renders training rows with an EMPTY think block (`<think></think>`), so the server ends the prompt the same way. A llama.cpp server with the same model leaves the think block OPEN, and the stock model then reasons before answering. On our evaluation the stock model refused correctly 0.906 of the time with the block open and 0.576 with it closed. Compare a trained adapter only with a stock run through the same route, and consider training with the block open.
- **Memory creep.** The serving process grew from 78 to 88 GiB over about a thousand requests because the allocator keeps freed blocks. The server now empties the cache after every request and retries once on out-of-memory.
- **One long prompt.** The model uses eager attention, which builds a (heads x L x L) matrix. A single prompt of about 14,000 tokens asked for 7.5 to 15 GiB on a card already holding 78 GiB and ended two evaluation runs at the same row. We tried reading long prompts in pieces through the model cache (`SERVE_CHUNK_OVER`). **It is wrong and is off by default:** on 20 held-out rows forced through that path, 9 answers changed and one was garbage, so continuing the cache with more than one token at a time is not equivalent in this model. Serve long prompts with the model split across both cards (`SPLIT_AT=44`), which has the room.

A partial evaluation can look complete: our harness scored a run that had stopped at row 183 of 859 and wrote a normal-looking result line. Check the row count and the server log before reading any score.

## Five silent faults

None of these raises an error. Each gives a model that trains on wrong numbers, or on a base that is not the one you think.

**1. Direct card-to-card copies arrive corrupted (AMD board, IOMMU in translated mode).** `tensor.to("cuda:1")` from `cuda:0` came back as zeros or stale data, every element wrong, while copies through host memory were exact. Booting the kernel with `iommu=pt` fixed it. `plumbing_check.py` tests for it in under a minute. Run it first. NVIDIA's CUDA documentation warns about this; it is easy to miss.

**2. Triton kernels launch on the current device, not the device of their tensors.** The trainer unpacks 4-bit weights with Triton kernels. After a split, layers on `cuda:1` were unpacked by a kernel launched on `cuda:0`. Same batch, same weights: loss 13.98 on one card, 11.78 after the split, and a different wrong answer on each run. The launcher wraps each kernel call in `torch.cuda.device(<the weights' device>)`. The mechanism is documented by Triton's maintainers; we found no report of the silent form.

**3. `eval()` on a nearly full card.** In eval mode the trainer's 4-bit layers keep an unpacked copy of their weights, which fills the card whatever the input length. The parity check runs in train mode with gradients off and dropout held off.

**4. A scatter-add with repeated indices is not repeatable.** The first bulk-experts version summed each token's expert outputs with `index_add_`. The same batch then gave losses 3e-4 apart between one card and two. Undoing the sort and summing over a fixed axis made it exact.

**5. Wrapping an FP8 layer for LoRA moves its frozen weight.** The trainer rebuilds a wrapped FP8 layer's base as `fp8.to(bf16) * scale.to(bf16)`, rounding the per-tensor scale to bf16 before the multiply. Frozen FP8 layers are materialised once by the loader. The two differ, so an adapter that adds exactly zero still changed the model's output (table above). `FP8_FP32=1` rebuilds in fp32 and rounds once, which reproduces the loader's weights exactly. This one is in the upstream tool's arithmetic and affects single-device use too.

One more, not silent but worth knowing: the loader keeps every packed weight as a view of a few pooled tensors, so deleting modules frees nothing until every view of a pool is gone. The bulk path builds its stacks on a staging device for that reason.

## Running hot

Every test before the real run drew 90 to 200 W per card, because the step was CPU-bound. With bulk experts and one copy per card both cards run at 97 to 100 % and about 600 W. In our case the upper card reached 91 C with its fan at 94 %, 2 C from its thermal limit, while the lower sat at 81 C. Capping the hot card at 450 W (`nvidia-smi -i 0 -pl 450`) brought it to 88 C for about 12 % of its speed. Check your temperatures the first time the cards are actually busy.

## Use

```bash
git clone https://github.com/NvMayMay/nvfp4-lora-spark        # tested at commit 4c0c007
pip install -e nvfp4-lora-spark                                 # plus torch, transformers, peft, triton

python plumbing_check.py                                        # must exit 0 before anything else

NVFP4_TRAINER=nvfp4-lora-spark/scripts/train_nvfp4_lora.py \
SPLIT_AT=44 PARITY_TOKENS=1024 BULK_EXPERTS=1 FP8_FP32=1 \
python split_launcher.py \
  --model-dir /path/to/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --family-config configs/nemotron_super_vl_120b.json \
  --train-target text \
  --target-modules in_proj,out_proj,q_proj,k_proj,v_proj,o_proj,fc1_latent_proj,fc2_latent_proj \
  --lora-r 64 --lora-alpha 128 --batch-size 1 --max-length 3072 \
  --output-dir out --dry-run
```

Everything after `split_launcher.py` is the upstream trainer's own arguments. Drop `--dry-run` and add `--train-file` for a real run. Read the `PARITY` line in the output: if the two losses differ, stop.

| Switch | Default | Meaning |
|---|---|---|
| `SPLIT_AT` | 44 | First layer on the second card. 0 = whole model on one card |
| `PARITY_TOKENS` | 0 | Length of the fixed batch for the one-card versus split check. 0 = skip |
| `BULK_EXPERTS` | 0 | 1 = stacked experts, one batched unpack and multiply per chunk |
| `BULK_STAGING` | cuda1 | Where stacks are built: the second card, or `cpu` (host memory) when the second card is busy |
| `BULK_SELFTEST` | 1 | Compare loop and bulk on one layer with the same random tokens before stacking |
| `FP8_FP32` | 0 | 1 = rebuild LoRA-wrapped FP8 base weights in fp32 |
| `GRAD_CKPT` | 1 | 0 = leave gradient checkpointing off |
| `SERVE` | 0 | 1 = serve instead of train (see above) |
| `SHARED_EXPERT_LORA` | 0 | 1 = allow `shared_up_proj,shared_down_proj` as targets without selecting routed experts. Untested |
| `FAST_KERNELS` | 0 | Hub Mamba kernels. Untested: installing the `kernels` package broke `transformers` 5.8.1 at import in our environment. Use a cloned environment |

Tested with torch 2.14.1 (CUDA 13.0), transformers 5.8.1, peft 0.19.1.

## What is in here

| File | What it does |
|---|---|
| `split_launcher.py` | The split, the expert shim, the Triton device pin, the parity check, batch fingerprints, per-card peak memory, and the switches above |
| `bulk_experts.py` | Stacked NVFP4 experts with a deterministic bulk forward and backward, and the one-layer self-test |
| `serve_hook.py` | OpenAI-style endpoint over the trained model: adapter load guards, greedy decoding, cache hygiene, chunked reading of long prompts |
| `smoke_client.py` | Sends held-out rows to the endpoint, times them and compares with the reference answers |
| `plumbing_check.py` | Copy integrity, gradient flow and hop timing between two cards, no model needed |
| `configs/nemotron_super_vl_120b.json` | Family config for the trainer: how this checkpoint's keys map to the transformers model, text-only |

## Limits

- One model, one checkpoint, one pair of cards. Other NVFP4 families will need their own shim or none.
- The adapter reaches 192 of the 272 modules NVIDIA's recipe adapts. The trainer matches targets by the last name component, so naming the shared experts would also select all 40,960 routed experts.
- About 110 to 150 tokens per second. A well-optimised stack should manage several times that; the remaining cost is per-token work, not fixed overhead.
- Serving works on one card for ordinary prompts. Very long prompts (about 14,000 tokens) need the split across both cards. The chunked-prefill path fails its own check and is disabled.
- No claim that an adapter trained this way improves on the stock model. That result will be reported whichever way it comes out.

## Licence and credit

Apache 2.0. The trainer is [nvfp4-lora-spark](https://github.com/NvMayMay/nvfp4-lora-spark) by NvMayMay; this launcher loads it at run time and copies none of it. Fault 5 is reported here as found in that tool at commit 4c0c007, with thanks for the tool: none of this would exist without it. The model is NVIDIA's; check its licence for your use.
