"""Two-card plumbing check: run this BEFORE any model. Under a minute, no model needed.

  1. prints each card's name, memory and negotiated PCIe link from nvidia-smi;
  2. copy integrity: a direct card-to-card tensor copy must arrive bit-identical (it did not on our box until the kernel was booted
     with iommu=pt: direct copies came back as zeros or stale data, with no error, while copies through host memory were exact);
  3. a tiny two-block network, one block per card: both blocks must receive a finite, non-zero gradient;
  4. times the hop for (tokens x 4096) bf16 activations in both directions.

    python plumbing_check.py        exit code 0 only if copies are exact and both gradients are present
"""
import json
import subprocess
import sys
import time

import torch

out = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpus": torch.cuda.device_count()}
if out["gpus"] < 2:
    print(json.dumps(out)); sys.exit("needs two visible cards")
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
                        "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    out["cards"] = [x.strip() for x in q]
except Exception as e:  # noqa: BLE001
    out["cards"] = f"nvidia-smi failed: {e}"

H = 4096
torch.manual_seed(0)
# Copy integrity FIRST: a direct card-to-card copy must arrive bit-identical. On this box,
# with the AMD IOMMU in translated mode, direct copies came back as zeros or stale data while copies through host memory were exact.
integ = {}
for src, dst in (("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
    t = torch.randn(1 << 22, device=src)
    ref = t.cpu()
    direct = t.to(dst)
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    integ[f"{src[-1]}->{dst[-1]}"] = {"direct_bad": int((direct.cpu() != ref).sum()), "via_host_bad": int((ref.to(dst).cpu() != ref).sum()),
                                      "elements": int(t.numel())}
out["copy_integrity"] = integ
out["copies_exact"] = all(v["direct_bad"] == 0 for v in integ.values())
a = torch.nn.Sequential(torch.nn.Linear(H, H), torch.nn.GELU(), torch.nn.Linear(H, H)).to("cuda:0", dtype=torch.bfloat16)
b = torch.nn.Sequential(torch.nn.Linear(H, H), torch.nn.GELU(), torch.nn.Linear(H, 1)).to("cuda:1", dtype=torch.bfloat16)
x = torch.randn(1024, H, device="cuda:0", dtype=torch.bfloat16)
h = a(x)                      # card 0
y = b(h.to("cuda:1"))         # hop 0 -> 1, card 1
loss = (y.float() - 1.0).pow(2).mean()   # a target of 1 keeps the loss and its gradients well away from zero
loss.backward()               # gradient hops 1 -> 0
ga = a[0].weight.grad
gb = b[0].weight.grad
out["loss"] = float(loss.detach())
out["grad_card0"] = {"finite": bool(torch.isfinite(ga).all()), "norm": float(ga.float().norm())}
out["grad_card1"] = {"finite": bool(torch.isfinite(gb).all()), "norm": float(gb.float().norm())}

hops = []
for tokens in (1024, 2048, 3072):
    t = torch.randn(tokens, H, device="cuda:0", dtype=torch.bfloat16)
    nbytes = t.numel() * 2
    for src, dst in (("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
        s = t.to(src)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        t0 = time.perf_counter()
        for _ in range(50):
            d = s.to(dst)
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        ms = (time.perf_counter() - t0) / 50 * 1000
        hops.append({"tokens": tokens, "direction": f"{src[-1]}->{dst[-1]}", "mb": round(nbytes / 1e6, 1), "ms_per_hop": round(ms, 3),
                     "gb_per_s": round(nbytes / 1e9 / (ms / 1000), 2) if ms > 0 else None})
out["hops"] = hops
ok = out["grad_card0"]["finite"] and out["grad_card1"]["finite"] and out["grad_card0"]["norm"] > 0 and out["grad_card1"]["norm"] > 0 and out["copies_exact"]
out["pass"] = bool(ok)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
