"""Bulk routed experts for NVFP4 Nemotron 3.5 Super under the nvfp4-lora-spark trainer.

The problem: the per-expert container needed to bind NVIDIA's per-expert NVFP4 checkpoint loops over
up to 512 experts per layer, and each expert's two linears unpack their 4-bit weights with their own Triton launch, in the forward,
again in the checkpoint recompute and again in the backward. About 41,000 launches per pass; 72 % of step time; the cards idle.

What this does instead, per MoE layer:
  * at load time, stack the 512 packed up-projections and the 512 packed down-projections (uint8 nibbles, fp8 block scales, one fp32
    scale each) into 3D buffers, and drop the 1,024 per-expert modules;
  * in the forward, sort the (token, expert) pairs by expert, take the experts in chunks of BULK_CHUNK (busiest first, so padding
    is small), unpack a whole chunk with ONE batched Triton launch and apply it with ONE batched matrix multiply per projection;
  * in the backward, unpack the chunk again and multiply the other way. The unpacked weights are never kept between passes.

The maths is the per-expert forward of transformers (NemotronHExperts, eager) term for term: up, activation, down, times the routing
weight, summed back per token. Frozen weights; gradients flow to the inputs only. No LoRA on routed experts (NVIDIA's recipe leaves
them frozen too).

    from bulk_experts import bulkify
    done, skipped = bulkify(model, container_cls, staging=torch.device("cuda:1"))
    # call after the trainer's loader and BEFORE any layer is moved to another card; container_cls is the per-expert ModuleList class
"""
import os

import torch
import torch.nn as nn

from nvfp4_lora.dequant import dequantize_nvfp4_weight_batched

BULK_CHUNK = int(os.environ.get("BULK_CHUNK", "128"))


class _BulkLinear(torch.autograd.Function):
    """y[e] = x[e] @ W[idx[e]].T for a chunk of experts, with W unpacked from 4 bits inside the call and again in backward."""

    @staticmethod
    def forward(ctx, x, u8, scale_fp8, scale2, idx, group_size, fmt):
        ctx.refs = (u8, scale_fp8, scale2, idx, group_size, fmt)
        ctx.x_dtype = x.dtype
        w = dequantize_nvfp4_weight_batched(u8, scale_fp8, scale2, group_size=group_size, out_dtype=torch.bfloat16, format=fmt,
                                            expert_idx=idx)                       # (e, out, in)
        y = torch.bmm(x.to(w.dtype), w.transpose(1, 2))                           # (e, C, out)
        del w
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y):
        u8, scale_fp8, scale2, idx, group_size, fmt = ctx.refs
        grad_x = None
        if ctx.needs_input_grad[0]:
            w = dequantize_nvfp4_weight_batched(u8, scale_fp8, scale2, group_size=group_size, out_dtype=torch.bfloat16, format=fmt,
                                                expert_idx=idx)
            grad_x = torch.bmm(grad_y.to(w.dtype), w).to(ctx.x_dtype)             # (e, C, in)
            del w
        return grad_x, None, None, None, None, None, None


def _packed(mod):
    """The three packed tensors of one of the trainer's NVFP4 linears, or None if the module is not one."""
    u8 = getattr(mod, "weight_uint8", None)
    s = getattr(mod, "weight_scale_fp8", None)
    s2 = getattr(mod, "weight_scale_2_fp32", None)
    if u8 is None or s is None or s2 is None:
        return None
    if getattr(mod, "bias", None) is not None or getattr(mod, "lora_A", None) is not None:
        return None
    return u8, s, s2


def stack_layer(experts, staging=None):
    """Turn one per-expert container (children with .up_proj / .down_proj NVFP4 linears) into stacked buffers on the same module.
    Returns False, leaving the module untouched, if any expert is not a plain frozen NVFP4 linear."""
    ups, downs = [], []
    for e in experts:
        a, b = _packed(e.up_proj), _packed(e.down_proj)
        if a is None or b is None:
            return False
        ups.append(a); downs.append(b)
    first_up, first_down = experts[0].up_proj, experts[0].down_proj
    fmt = getattr(first_up, "nvfp4_format", "modelopt")
    gs = int(getattr(first_up, "group_size", 16))
    if any(getattr(e.up_proj, "nvfp4_format", fmt) != fmt or getattr(e.down_proj, "nvfp4_format", fmt) != fmt for e in experts):
        return False
    if int(getattr(first_down, "group_size", gs)) != gs:
        return False
    with torch.no_grad():
        for name, parts in (("up", ups), ("down", downs)):
            for suffix, j in (("u8", 0), ("scale", 1), ("scale2", 2)):
                st = torch.stack([(q[j].reshape(()).to(torch.float32) if j == 2 else q[j]) for q in parts]).contiguous()
                if staging is not None and st.device != staging:
                    st = st.to(staging)          # the source tensors are views of the loader's pools: see bulkify
                experts.register_buffer(f"{name}_{suffix}", st, persistent=False)
                del st
        del parts
    object.__setattr__(experts, "_bulk_fmt", fmt)
    object.__setattr__(experts, "_bulk_gs", gs)
    del ups, downs
    del experts[:]                      # the 1,024 per-expert modules of this layer and their packed copies go
    object.__setattr__(experts, "_bulk", True)
    return True


def bulk_forward(self, hidden_states, top_k_index, top_k_weights):
    """Same contract as NemotronHExperts.forward: hidden_states (N, D), top_k_index (N, K), top_k_weights (N, K) -> (N, D)."""
    n_tok, k = top_k_index.shape
    dev = hidden_states.device
    with torch.no_grad():
        e_flat = top_k_index.reshape(-1)
        t_flat = torch.arange(n_tok, device=dev).repeat_interleave(k)
        counts = torch.bincount(e_flat, minlength=self.num_experts)
        by_load = torch.argsort(counts, descending=True)          # busiest experts first: padding per chunk stays small
        rank_of = torch.empty_like(by_load)
        rank_of[by_load] = torch.arange(self.num_experts, device=dev)
        order = torch.argsort(rank_of[e_flat], stable=True)
        r_sorted = rank_of[e_flat][order]                          # rank of each pair's expert, ascending
        t_sorted = t_flat[order]
        counts_r = counts[by_load]
        starts = torch.cumsum(counts_r, 0) - counts_r
        pos = torch.arange(r_sorted.numel(), device=dev) - starts[r_sorted]      # slot of each pair inside its expert
        n_hit = int((counts_r > 0).sum())                          # one host sync per layer
        bounds = torch.cat([starts, starts.new_tensor([r_sorted.numel()])]).tolist()
        cmax = counts_r.tolist()
    w_sorted = top_k_weights.reshape(-1)[order]
    x_sorted = hidden_states[t_sorted]                             # (P, D), autograd carries the gather
    outs = []
    for a in range(0, n_hit, BULK_CHUNK):
        b = min(a + BULK_CHUNK, n_hit)
        lo, hi = bounds[a], bounds[b]
        if hi <= lo:
            break                                                  # experts are in order of load: nothing after an empty chunk
        c = cmax[a]                                                # largest count in the chunk (sorted, so it is the first)
        le = r_sorted[lo:hi] - a
        lp = pos[lo:hi]
        xp = x_sorted.new_zeros((b - a, c, x_sorted.shape[-1]))
        xp = xp.index_put((le, lp), x_sorted[lo:hi])
        idx = by_load[a:b].contiguous()
        h = _BulkLinear.apply(xp, self.up_u8, self.up_scale, self.up_scale2, idx, self._bulk_gs, self._bulk_fmt)
        h = self._act(h)
        y = _BulkLinear.apply(h, self.down_u8, self.down_scale, self.down_scale2, idx, self._bulk_gs, self._bulk_fmt)
        outs.append((y[le, lp] * w_sorted[lo:hi, None]).to(top_k_weights.dtype))
    # Sum each token's K contributions in a FIXED order. A scatter-add with repeated token indices adds in whatever order the card happens to run it, so the same batch gave losses 3e-4 apart between one card and
    # the split. Undo the sort instead: pair p of token t sits at row t*K + j, so a reshape and a sum over K is deterministic.
    contrib = torch.cat(outs, 0)                                   # (P, D) in expert-sorted order
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=dev)
    final = contrib[inv].view(n_tok, k, -1).sum(1)
    return final.to(hidden_states.dtype)


def bulkify(model, container_cls, staging=None):
    """Stack every per-expert container in the model. Returns (stacked, skipped).

    The trainer's loader keeps every packed weight as a VIEW of a few large pooled tensors, so dropping a layer's per-expert modules
    frees nothing until every view of a pool is gone, and stacking in place doubles the memory. So the stacks are built on a staging card (the empty second card), the pools on the
    home card then free in one go, and the stacks come home."""
    done = skipped = 0
    homes = []
    selftest = os.environ.get("BULK_SELFTEST", "1") == "1"
    for mod in list(model.modules()):
        if isinstance(mod, container_cls) and not getattr(mod, "_bulk", False) and len(mod) > 0:
            home = next(mod.buffers()).device
            probe = None
            if selftest and done == 0:
                # Direct check of the maths on the first layer: the SAME random tokens and routing through the per-expert loop
                # (before stacking) and through the bulk path (after). No model around it, so nothing else can hide a difference.
                g = torch.Generator(device="cpu").manual_seed(4321)
                d_in = mod[0].up_proj.in_features
                kk = int(os.environ.get("BULK_SELFTEST_K", "22"))
                xs = (torch.randn(384, d_in, generator=g) * 0.5).to(home, dtype=torch.bfloat16)
                ti = torch.stack([torch.randperm(mod.num_experts, generator=g)[:kk] for _ in range(384)]).to(home)
                tw = torch.rand(384, kk, generator=g).to(home, dtype=torch.bfloat16)
                was = mod.training
                mod.train()
                with torch.no_grad():
                    ref = mod(xs, ti, tw).float()
                mod.train(was)
                probe = (xs, ti, tw, ref, was)
            if stack_layer(mod, staging=staging):
                done += 1
                homes.append((mod, home))
                if probe is not None:
                    xs, ti, tw, ref, was = probe
                    mod.to(home)
                    mod.train()
                    with torch.no_grad():
                        got = mod(xs, ti, tw).float()
                        again = mod(xs, ti, tw).float()
                    mod.train(was)
                    scale = ref.abs().mean().item()
                    print(f"bulk_experts: SELFTEST first layer, 384 tokens x {kk} experts: loop vs bulk max abs diff "
                          f"{(got - ref).abs().max().item():.3e}, mean abs diff {(got - ref).abs().mean().item():.3e}, "
                          f"mean abs output {scale:.3e}; bulk vs bulk repeat max abs diff {(got - again).abs().max().item():.3e}",
                          flush=True)
                    if staging is not None:
                        mod.to(staging)
                    del xs, ti, tw, ref, got, again, probe
            else:
                skipped += 1
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    if staging is not None:
        for mod, home in homes:
            if home != staging:
                mod.to(home)
        torch.cuda.empty_cache()
    return done, skipped
