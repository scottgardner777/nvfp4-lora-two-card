"""Two-card launcher for the NVFP4 LoRA trainer of nvfp4-lora-spark (Apache 2.0) on Nemotron 3.5 Super VL 120B-A12B.

The upstream trainer runs on ONE device. This launcher leaves its loader and training loop unchanged and adds:

1. An expert shim. transformers builds the routed experts of NemotronH as one fused module; the NVFP4 checkpoint stores them per
   expert. A per-expert container is swapped in so the checkpoint keys bind. The forward is the transformers forward line for line.
2. The split. After the trainer has loaded the whole model on cuda:0, layers SPLIT_AT.. and the final norm move to cuda:1, the 4-bit
   layers that moved get scratch buffers on cuda:1, every moved layer pulls its inputs to cuda:1, and the hidden state returns to
   cuda:0 at the output head, so the loss is computed where the labels are.
3. A device pin for the Triton unpacking kernels. A Triton kernel launches on the CURRENT CUDA device, not the device of its tensors.
   Without the pin, layers on cuda:1 are unpacked by a kernel launched on cuda:0: no error, wrong numbers that change run to run.
4. A parity check (PARITY_TOKENS=N). One fixed batch, loss before the split and after it, in the same process. They must be equal.
5. A fingerprint of every batch sent to the model, so two runs can be shown to have used the same input.
6. BULK_EXPERTS=1: the routed experts of each layer stacked and applied in bulk (bulk_experts.py). About 4.4 times faster per step.
7. FP8_FP32=1: LoRA-wrapped FP8 layers rebuild their frozen base weight in fp32 and round once, which reproduces the loader's own
   frozen weights exactly. As shipped, the trainer rounds the scale to bf16 first and the base moves slightly.
8. GRAD_CKPT=0: leave gradient checkpointing off (about 1.4 times faster, about 12 GiB more per card at 640 tokens).
9. BULK_STAGING=cpu|cuda1: where the expert stacks are built while the loader's pooled weights are released.
10. SERVE=1: do not train; load the model (and an adapter, SERVE_ADAPTER=dir) exactly as training does and answer an
    OpenAI-style /v1/chat/completions endpoint (serve_hook.py), so an existing evaluation harness can sit the trained model.
11. SHARED_EXPERT_LORA=1 (untested): let --target-modules name shared_up_proj,shared_down_proj without selecting routed experts.

    NVFP4_TRAINER=/path/to/nvfp4-lora-spark/scripts/train_nvfp4_lora.py SPLIT_AT=44 PARITY_TOKENS=1024 python split_launcher.py <the trainer's own arguments>

SPLIT_AT=0 disables the split (one-card behaviour through the same code). Per-card peak memory is printed at exit.
"""
import atexit
import os
import sys

import torch
import torch.nn as nn
import transformers.models.nemotron_h.modeling_nemotron_h as M
from transformers.activations import ACT2FN

TRAINER = os.environ.get("NVFP4_TRAINER", "nvfp4-lora-spark/scripts/train_nvfp4_lora.py")
SPLIT_AT = int(os.environ.get("SPLIT_AT", "44"))
DEV0, DEV1 = torch.device("cuda:0"), torch.device("cuda:1")


class _Expert(nn.Module):
    def __init__(self, in_dim, inter_dim):
        super().__init__()
        self.up_proj = nn.Linear(in_dim, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, in_dim, bias=False)


class PerExpertNemotronHExperts(nn.ModuleList):
    """Children are named "0".."N-1", so parameters live at experts.<N>.up_proj / experts.<N>.down_proj, as on disk."""

    def __init__(self, config):
        in_dim = config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
        super().__init__([_Expert(in_dim, config.moe_intermediate_size) for _ in range(config.n_routed_experts)])
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        object.__setattr__(self, "_act", ACT2FN[config.mlp_hidden_act])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if getattr(self, "_bulk", False):
            return _bulk_forward(self, hidden_states, top_k_index, top_k_weights)
        final_hidden_states = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1)
        for expert_idx in expert_hit:
            expert_idx = expert_idx.item()
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            current_state = hidden_states[token_idx]
            e = self[expert_idx]
            current_hidden_states = e.up_proj(current_state)
            current_hidden_states = self._act(current_hidden_states)
            current_hidden_states = e.down_proj(current_hidden_states)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states.to(hidden_states.dtype)


_orig_moe_init = M.NemotronHMoE.__init__


def _moe_init(self, config, *a, **k):
    _orig_moe_init(self, config, *a, **k)
    self.experts = PerExpertNemotronHExperts(config)


M.NemotronHMoE.__init__ = _moe_init
print("split_launcher: NemotronHMoE.experts -> per-expert container", flush=True)

# Fast Mamba kernels, behind a switch so every claim about them has a control arm (FAST_KERNELS=0 is the path all results before
# used). transformers pins version 1 of the hub kernel, which has no build for torch 2.14 / CUDA 13.0; version 5 does.
FAST_KERNELS = os.environ.get("FAST_KERNELS", "0") == "1"
if FAST_KERNELS:
    import transformers.integrations.hub_kernels as _HK
    _HK._HUB_KERNEL_MAPPING["mamba-ssm"] = {"repo_id": "kernels-community/mamba-ssm", "version": 5}
else:
    M.lazy_load_kernel = lambda *a, **k: None
print(f"split_launcher: FAST_KERNELS={int(FAST_KERNELS)}", flush=True)


def _first_tensor_device(args, kwargs):
    for x in list(args) + list(kwargs.values()):
        if torch.is_tensor(x) and x.is_cuda:
            return x.device
    return None


def _pin(fn):
    if fn is None or getattr(fn, "_pinned", False):
        return fn

    def wrapped(*a, **k):
        dev = _first_tensor_device(a, k)
        if dev is None:
            return fn(*a, **k)
        with torch.cuda.device(dev):
            return fn(*a, **k)
    wrapped._pinned = True
    return wrapped


def pin_mamba_kernels():
    """The Mamba fast path is Triton too: same current-device trap as the unpacking kernels. Pin each to its tensors' card."""
    names = ("selective_state_update", "mamba_chunk_scan_combined", "mamba_split_conv1d_scan_combined", "causal_conv1d_fn",
             "causal_conv1d_update")
    done = []
    for name in names:
        fn = getattr(M, name, None)
        if fn is not None:
            setattr(M, name, _pin(fn)); done.append(name)
    print(f"split_launcher: fast path available={getattr(M, 'is_fast_path_available', None)}; pinned {done}", flush=True)


def _to(obj, dev):
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_to(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _to(v, dev) for k, v in obj.items()}
    return obj


def _mover(dev):
    def hook(_module, args, kwargs):
        return _to(args, dev), _to(kwargs, dev)
    return hook


def _gib(dev):
    free, total = torch.cuda.mem_get_info(dev)
    return round((total - free) / 2**30, 2)


def split_across_cards(model):
    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model if hasattr(lm, "model") else lm.backbone
    layers = core.layers
    n = len(layers)
    k = SPLIT_AT
    if k <= 0 or k >= n:
        print(f"split_launcher: SPLIT_AT={k} of {n}: no split", flush=True)
        return model
    print(f"split_launcher: before split  card0 {_gib(0)} GiB  card1 {_gib(1)} GiB", flush=True)
    for i in range(k, n):
        layers[i].to(DEV1)
    moved_norm = []
    for name in ("norm_f", "final_layernorm", "norm"):
        mod = getattr(core, name, None)
        if isinstance(mod, nn.Module):
            mod.to(DEV1); moved_norm.append(name)
    # scratch buffers of the 4-bit layers are plain attributes, not registered buffers, so .to() does not move them: re-pool on cuda:1
    pool, rehomed = {}, 0
    for i in range(k, n):
        for mod in layers[i].modules():
            ws = getattr(mod, "w_bf16_workspace", None)
            if torch.is_tensor(ws) and ws.device != DEV1:
                key = (tuple(ws.shape), ws.dtype)
                if key not in pool:
                    pool[key] = torch.empty(ws.shape, dtype=ws.dtype, device=DEV1, requires_grad=False)
                mod.w_bf16_workspace = pool[key]; rehomed += 1
    # anything else left behind as a plain tensor attribute on a moved module is reported, not guessed at
    stray = 0
    for i in range(k, n):
        for mname, mod in layers[i].named_modules():
            for aname, val in vars(mod).items():
                if torch.is_tensor(val) and val.device.type == "cuda" and val.device != DEV1 and aname != "w_bf16_workspace":
                    setattr(mod, aname, val.to(DEV1)); stray += 1
    # EVERY moved layer gets the mover, not only the first: the parent loop hands each layer the attention mask (and any other
    # side inputs) from cuda:0 on every call. an attention layer on cuda:1 met a mask on cuda:0.
    for i in range(k, n):
        layers[i].register_forward_pre_hook(_mover(DEV1), with_kwargs=True)
    head_hooks = []
    for name in ("lm_head",):
        head = getattr(lm, name, None)
        if isinstance(head, nn.Module):
            head.register_forward_pre_hook(_mover(DEV0), with_kwargs=True); head_hooks.append(name)
    torch.cuda.empty_cache()
    print(f"split_launcher: layers {k}..{n - 1} + {moved_norm or 'no final norm found'} on cuda:1; {rehomed} scratch buffers re-homed "
          f"({len(pool)} shapes), {stray} other tensors moved; hidden state returns to cuda:0 at {head_hooks or 'NO HEAD FOUND'}", flush=True)
    print(f"split_launcher: after split   card0 {_gib(0)} GiB  card1 {_gib(1)} GiB", flush=True)
    for i in (0, 1):
        torch.cuda.reset_peak_memory_stats(i)
    return model


def _report():
    try:
        for i in (0, 1):
            print(f"split_launcher: PEAK card{i} allocated {torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB, "
                  f"in use now {_gib(i)} GiB", flush=True)
    except Exception as e:  # noqa: BLE001
        print("split_launcher: peak report failed:", e, flush=True)


atexit.register(_report)
# the trainer ends with os._exit(0), which skips atexit handlers: report the per-card peaks just before that exit as well
_real_exit = os._exit


def _exit_with_report(code=0):
    _report()
    sys.stdout.flush()
    _real_exit(code)


os._exit = _exit_with_report

# Define the trainer's functions WITHOUT running it, wrap its loader, then run its main: its loop then sees the split model.
ns = {"__name__": "nvfp4_trainer", "__file__": TRAINER}
sys.argv = [TRAINER] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(TRAINER))
sys.path.insert(0, os.path.dirname(os.path.dirname(TRAINER)))
# SHARED_EXPERT_LORA=1 (UNTESTED until a card is free): let the adapter take the 80 shared-expert projections without the 40,960
# routed ones. The trainer picks targets by the LAST name component, and both kinds are called up_proj / down_proj. Its loader is
# re-compiled here with one change: a module under ".shared_experts." reports its leaf as shared_up_proj / shared_down_proj, so
# --target-modules can name those two and nothing else changes. Refuses to run if the loader source is not the one this was
# written against (three known places).
if os.environ.get("SHARED_EXPERT_LORA", "0") == "1":
    import nvfp4_lora.loader as _LD  # noqa: E402
    _src = open(_LD.__file__, encoding="utf-8").read()
    _n1 = _src.count('p.rsplit(".", 1)[-1] == suffix')
    _n2 = _src.count('suffix = name.split(".")[-1]')
    if (_n1, _n2) != (1, 2):
        raise RuntimeError(f"SHARED_EXPERT_LORA: loader source differs from the version this patch knows ({_n1}, {_n2}); not applied")
    _src = _src.replace('p.rsplit(".", 1)[-1] == suffix', "_leaf_name(p) == suffix").replace(
        'suffix = name.split(".")[-1]', "suffix = _leaf_name(name)")
    _helper = chr(10).join([
        "def _leaf_name(path):",
        "    parts = path.split('.')",
        "    if len(parts) > 1 and parts[-2] == 'shared_experts':",
        "        return 'shared_' + parts[-1]",
        "    return parts[-1]",
        "",
    ])
    _LD.__dict__["_leaf_name"] = None
    exec(compile(_helper, "<leaf_name>", "exec"), _LD.__dict__)
    exec(compile(_src, _LD.__file__, "exec"), _LD.__dict__)
    print("split_launcher: SHARED_EXPERT_LORA=1: loader re-compiled; name shared_up_proj,shared_down_proj in --target-modules", flush=True)

exec(compile(open(TRAINER, encoding="utf-8").read(), TRAINER, "exec"), ns)
_orig_load = ns["load_model"]

# Bulk routed experts (bulk_experts.py), behind a switch: BULK_EXPERTS=0 is the per-expert loop every result up to used.
import time  # noqa: E402

BULK_EXPERTS = os.environ.get("BULK_EXPERTS", "0") == "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bulk_experts import BULK_CHUNK as _BULK_CHUNK, bulk_forward as _bulk_forward, bulkify as _bulkify  # noqa: E402
print(f"split_launcher: BULK_EXPERTS={int(BULK_EXPERTS)}", flush=True)

# FP8_FP32=1: LoRA-wrapped FP8 layers rebuild their base weight in fp32 and round once to bf16. The trainer rounds the scale to bf16
# first (about 3 significant figures) and multiplies in bf16, which moved the parity loss by 0.18 % when the Mamba projections were
# wrapped. FP8_FP32=0 is the trainer as shipped (the control arm).
FP8_FP32 = os.environ.get("FP8_FP32", "0") == "1"
if FP8_FP32:
    import nvfp4_lora.linear as _NL  # noqa: E402

    def _fp8_w(weight_fp8, weight_scale, dtype):
        return (weight_fp8.to(torch.float32) * weight_scale.to(torch.float32)).to(dtype)

    def _fp8_fwd(ctx, x, weight_fp8, weight_scale):
        ctx.save_for_backward(weight_fp8, weight_scale)
        return torch.nn.functional.linear(x, _fp8_w(weight_fp8, weight_scale, x.dtype), bias=None)

    def _fp8_bwd(ctx, grad_output):
        weight_fp8, weight_scale = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = grad_output @ _fp8_w(weight_fp8, weight_scale, grad_output.dtype)
        return grad_x, None, None

    _NL._FP8DequantLinear.forward = staticmethod(_fp8_fwd)
    _NL._FP8DequantLinear.backward = staticmethod(_fp8_bwd)
print(f"split_launcher: FP8_FP32={int(FP8_FP32)}", flush=True)

# GRAD_CKPT=0: the trainer switches gradient checkpointing on unconditionally (every layer's forward is redone in backward to save
# memory). With this switch its enable call becomes a no-op. Default 1 = the trainer as shipped.
GRAD_CKPT = os.environ.get("GRAD_CKPT", "1") == "1"
print(f"split_launcher: GRAD_CKPT={int(GRAD_CKPT)}", flush=True)

# The tool's unpacking kernels are Triton kernels, and a Triton kernel launches on the CURRENT CUDA device, not on the device its
# tensors live on. With the model on one card the two are the same. After the split, the layers on cuda:1 had their 4-bit weights
# unpacked by a kernel launched on cuda:0: no error, wrong and run-to-run different numbers. Each kernel call is therefore made with the tensors' own card selected.
import nvfp4_lora.triton_dequant as _TD  # noqa: E402


def _on_own_device(fn):
    def wrapped(weight_uint8, *a, **k):
        with torch.cuda.device(weight_uint8.device):
            return fn(weight_uint8, *a, **k)
    return wrapped


for _name in ("triton_dequant_nvfp4", "triton_dequant_nvfp4_batched"):
    setattr(_TD, _name, _on_own_device(getattr(_TD, _name)))
print("split_launcher: Triton unpacking kernels pinned to the card their tensors are on", flush=True)


def _parity_loss(model, ids):
    """Loss of one fixed batch, no gradients, dropout off. Called before and after the split in the SAME process, so the two numbers
    differ only if moving the layers changed the maths."""
    # TRAIN mode on purpose (found): in eval mode every 4-bit layer unpacks its weights to bf16 and KEEPS them
    # (linear.py _eval_weight), which fills a card whatever the input length. Train mode unpacks into the shared scratch buffer, as
    # the real training step does. Dropout layers are switched off by hand so the two passes are deterministic.
    was_training = model.training
    model.train()
    live = [m for m in model.modules() if isinstance(m, nn.Dropout) and m.p > 0]
    for m in live:
        m.eval()
    print(f"split_launcher: parity pass in train mode, {len(live)} dropout layers held off", flush=True)
    with torch.no_grad():
        out = model(input_ids=ids, labels=ids.clone(), attention_mask=torch.ones_like(ids))
    for m in live:
        m.train()
    if not was_training:
        model.eval()
    return float(out.loss.detach().float().cpu())


def _load_and_split(*a, **k):
    model = _orig_load(*a, **k)
    pin_mamba_kernels()
    if not GRAD_CKPT:
        for holder in (model, getattr(model, "language_model", None)):
            if holder is not None and hasattr(holder, "gradient_checkpointing_enable"):
                holder.gradient_checkpointing_enable = lambda *a2, **k2: None
        print("split_launcher: gradient checkpointing left OFF", flush=True)
    if BULK_EXPERTS:
        t0 = time.perf_counter()
        stage = torch.device("cpu") if os.environ.get("BULK_STAGING", "cuda1") == "cpu" else DEV1
        done, skipped = _bulkify(model, PerExpertNemotronHExperts, staging=stage)
        print(f"split_launcher: BULK_EXPERTS=1: {done} expert layers stacked, {skipped} left on the loop, chunk {_BULK_CHUNK}, "
              f"{time.perf_counter() - t0:.1f} s; card0 {_gib(0)} GiB card1 {_gib(1)} GiB", flush=True)
    n_par = int(os.environ.get("PARITY_TOKENS", "0"))
    if os.environ.get("SERVE", "0") == "1":
        # G3: answer the exam's endpoint with this exact model (serve_hook.py) and never hand it to the trainer loop.
        model = split_across_cards(model)
        from serve_hook import serve_forever
        mdir = sys.argv[sys.argv.index("--model-dir") + 1]
        serve_forever(model, mdir, ns.get("_load_adapter_weights"))
    if n_par <= 0:
        return split_across_cards(model)
    g = torch.Generator(device="cpu").manual_seed(1234)
    vocab = int(getattr(model.config, "vocab_size", 0) or model.language_model.config.vocab_size)
    ids = torch.randint(0, vocab, (1, n_par), generator=g).to(DEV0)
    before = _parity_loss(model, ids)
    model = split_across_cards(model)
    after = _parity_loss(model, ids)
    rel = abs(after - before) / max(abs(before), 1e-9)
    print(f"split_launcher: PARITY {n_par} tokens, same batch, same process: one-card loss {before:.6f}  split loss {after:.6f}  "
          f"relative difference {rel:.2e}", flush=True)
    for i in (0, 1):
        torch.cuda.reset_peak_memory_stats(i)
    return model


ns["load_model"] = _load_and_split

# Fingerprint every batch the trainer sends to the model, so two runs can be shown to have used the SAME synthetic batch (or not).
import hashlib  # noqa: E402

_orig_move = ns["_move_batch_to_device"]


def _move_and_fingerprint(batch, *a, **k):
    try:
        ids = batch["input_ids"]
        h = hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest()[:16]
        print(f"split_launcher: BATCH input_ids shape {tuple(ids.shape)} sha256 {h} first8 {ids.flatten()[:8].tolist()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print("split_launcher: batch fingerprint failed:", e, flush=True)
    return _orig_move(batch, *a, **k)


ns["_move_batch_to_device"] = _move_and_fingerprint
ns["main"]()
