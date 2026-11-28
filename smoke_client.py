"""Smoke test client. Sends held-out training-style rows to the adapter server and times them.

    python3 smoke_client.py --url http://127.0.0.1:8006 --rows val.jsonl --n 20 --out stock.jsonl

Each row is {"messages": [system, user, assistant]}: the system and user turns are sent, the assistant turn is the reference.
Prints, per row: seconds, prompt and answer tokens, whether the answer equals the reference (exact, case-insensitive, trailing
full stop ignored), and the first 90 characters of both. This is a plumbing check on rows from the training distribution; it is
NOT an exam and its match rate is not a result.
"""
import argparse
import json
import os
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8006")
ap.add_argument("--rows", default="val.jsonl")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--max-tokens", type=int, default=120)
ap.add_argument("--out", default="")
a = ap.parse_args()

key = ""
kf = os.path.expanduser(os.environ.get("SERVE_KEY_FILE", ""))
if kf and os.path.exists(kf):
    key = open(kf).read().strip()


def norm(s):
    return " ".join(s.strip().rstrip(".").lower().split())


rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")][: a.n]
res, t_all = [], time.time()
for i, r in enumerate(rows):
    msgs = [m for m in r["messages"] if m["role"] != "assistant"]
    ref = [m for m in r["messages"] if m["role"] == "assistant"][-1]["content"]
    body = json.dumps({"messages": msgs, "max_tokens": a.max_tokens, "temperature": 0}).encode("utf-8")
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as f:
            j = json.loads(f.read())
        ans = j["choices"][0]["message"]["content"]
        u = j.get("usage", {})
        rec = {"i": i, "s": round(time.time() - t0, 2), "prompt_tokens": u.get("prompt_tokens"), "answer_tokens": u.get("completion_tokens"),
               "finish": j["choices"][0].get("finish_reason"), "match": norm(ans) == norm(ref), "refusal_ref": norm(ref) == "the dossier does not say",
               "answer": ans, "reference": ref}
    except Exception as e:  # noqa: BLE001
        rec = {"i": i, "s": round(time.time() - t0, 2), "error": f"{type(e).__name__}: {str(e)[:200]}"}
    res.append(rec)
    if "error" in rec:
        print(f"{i:3d}  {rec['s']:6.1f}s  ERROR {rec['error']}", flush=True)
    else:
        print(f"{i:3d}  {rec['s']:6.1f}s  p{rec['prompt_tokens']} a{rec['answer_tokens']} {rec['finish']:6s} match={int(rec['match'])}  "
              f"ANS {rec['answer'][:90]!r}  REF {rec['reference'][:90]!r}", flush=True)
ok = [x for x in res if "error" not in x]
if ok:
    tot = sum(x["s"] for x in ok)
    print(f"SUMMARY rows {len(ok)} errors {len(res) - len(ok)} mean {tot / len(ok):.1f} s/row, {sum(x['prompt_tokens'] or 0 for x in ok) / max(tot, 1e-9):.0f} prompt tokens/s, "
          f"exact match {sum(x['match'] for x in ok)}/{len(ok)} (refusal rows {sum(x['refusal_ref'] for x in ok)}, of which matched "
          f"{sum(x['match'] for x in ok if x['refusal_ref'])}); wall {time.time() - t_all:.0f} s", flush=True)
if a.out:
    with open(a.out, "w", encoding="utf-8") as o:
        for x in res:
            o.write(json.dumps(x, ensure_ascii=False) + "\n")
