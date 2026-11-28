"""Serve the NVFP4 model, with or without a trained adapter, on an OpenAI-style endpoint.

An adapter trained through split_launcher.py has no served form. This module is called by the launcher (SERVE=1) AFTER the
trainer's own loader has built the model: same loader, same bulk experts, same FP8 rebuild as in training. It loads the adapter
with the trainer's own function and answers requests with greedy decoding. Nothing is merged or re-quantised, so the served
model is exactly the trained one.

Env:  SERVE_PORT=8006  SERVE_ADAPTER=/path/to/adapter_dir | none  SERVE_HOSTS=127.0.0.1  SERVE_KEY_FILE=/path/to/bearer_key (optional)
      SERVE_CHUNK_OVER (off by default)  SERVE_CHUNK=1024   EXPERIMENTAL AND WRONG: reading a long prompt in pieces through the cache
      changed 9 of 20 answers in our check. Left in only so the failure can be reproduced. Use SPLIT_AT=44 for long prompts.
Endpoints:  GET /health -> {"status": "ok"}    POST /v1/chat/completions {messages, max_tokens}  (temperature ignored: greedy)
One request at a time (a lock). Guards: refuses to serve "with an adapter" if every lora_B is zero, and refuses to serve "stock"
if any lora_B is non-zero.

Prompt format: the generation prompt ends with an EMPTY think block (<think></think>), the form the trainer renders training
rows in. A server that leaves the think block open lets the stock model reason first and scores very differently; compare a
trained adapter only with a stock sitting through this same route.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch


def _log(msg):
    print(f"serve_hook: {time.strftime('%H:%M:%S', time.gmtime())} {msg}", flush=True)


class Engine:
    def __init__(self, model, tokenizer):
        self.model = model
        self.lm = model.language_model if hasattr(model, "language_model") else model
        self.tok = tokenizer
        self.lock = threading.Lock()
        self.dev = next(self.lm.parameters()).device
        stops = {tokenizer.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = tokenizer.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id:
                stops.add(i)
        self.stops = sorted(x for x in stops if x is not None)
        self.use_cache = os.environ.get("SERVE_USE_CACHE", "1") == "1"
        # Long prompts: the model's attention is the eager kind, which builds a (heads x L x L) matrix; at about 14,000 tokens that
        # is a single 7.5 to 15 GiB allocation on a card already holding 78 GiB, and one row of that size ended two evaluation runs
        #. Prompts over SERVE_CHUNK_OVER tokens are therefore read in pieces of SERVE_CHUNK tokens
        # through the model's own cache, then decoded greedily one token at a time. Shorter prompts take the path they always took.
        self.chunk_over = int(os.environ.get("SERVE_CHUNK_OVER", "1000000000"))
        self.chunk = int(os.environ.get("SERVE_CHUNK", "1024"))
        self.n_chunked = 0
        self.n = 0
        self.shown = False

    def render(self, messages):
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # The trained rows carry an empty think block before the answer (the template's no-thinking form). Make the generation
        # prompt end the same way whatever the template did with enable_thinking, so stock and adapter are asked identically.
        if not text.rstrip().endswith("</think>"):
            text = text + ("" if text.endswith("\n") or text.endswith(">") else "") + "<think></think>"
        return text

    @torch.no_grad()
    def complete(self, messages, max_tokens):
        text = self.render(messages)
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
        if not self.shown:
            _log("first prompt ends with: " + repr(text[-160:]))
            self.shown = True
        t0 = time.perf_counter()
        n_prompt = ids.shape[1]
        out_ids, finish = [], "length"
        if n_prompt > self.chunk_over:
            self.n_chunked += 1
            _log(f"long prompt: {n_prompt} tokens, read in pieces of {self.chunk} (chunked request {self.n_chunked})")
            pkv, pos, logits = None, 0, None
            while pos < n_prompt:
                end = min(pos + self.chunk, n_prompt)
                o = self.lm(input_ids=ids[:, pos:end], past_key_values=pkv, use_cache=True)
                pkv, logits = o.past_key_values, o.logits[0, -1]
                pos = end
                del o
            for _ in range(max_tokens):
                nxt = int(torch.argmax(logits))
                out_ids.append(nxt)
                if nxt in self.stops:
                    finish = "stop"
                    break
                o = self.lm(input_ids=torch.tensor([[nxt]], device=self.dev), past_key_values=pkv, use_cache=True)
                pkv, logits = o.past_key_values, o.logits[0, -1]
                del o
            del pkv
        elif self.use_cache:
            try:
                gen = self.lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False,
                                       use_cache=True, eos_token_id=self.stops, pad_token_id=self.stops[0])
                out_ids = gen[0][n_prompt:].tolist()
                if out_ids and out_ids[-1] in self.stops:
                    finish = "stop"
            except torch.OutOfMemoryError:
                raise                                   # memory, not a caching fault: the handler frees and retries
            except Exception as e:  # noqa: BLE001
                _log(f"cached generate failed ({type(e).__name__}: {str(e)[:200]}); falling back to uncached greedy for the session")
                self.use_cache = False
                out_ids = []
        if not self.use_cache and not out_ids and n_prompt <= self.chunk_over:
            cur = ids
            for _ in range(max_tokens):
                logits = self.lm(input_ids=cur, attention_mask=torch.ones_like(cur), use_cache=False).logits[0, -1]
                nxt = int(torch.argmax(logits))
                out_ids.append(nxt)
                if nxt in self.stops:
                    finish = "stop"
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device=self.dev)], 1)
        while out_ids and out_ids[-1] in self.stops:
            out_ids.pop()
        content = self.tok.decode(out_ids, skip_special_tokens=True).strip()
        dt = time.perf_counter() - t0
        self.n += 1
        if self.n <= 3 or self.n % 50 == 0:
            _log(f"request {self.n}: prompt {n_prompt} tokens, answer {len(out_ids)} tokens, {dt:.1f} s, finish {finish}")
        return {"id": f"cmpl-{self.n}", "object": "chat.completion", "created": int(time.time()), "model": "nemotron-super-nvfp4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(out_ids), "total_tokens": n_prompt + len(out_ids)},
                "timings": {"prompt_n": n_prompt, "prompt_ms": 0, "predicted_n": len(out_ids), "predicted_ms": round(dt * 1000)}}


def make_handler(engine, key):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            return

        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", "/v1/health"):
                return self._send(200, {"status": "ok"})
            if self.path.rstrip("/") == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": "nemotron-super-nvfp4", "object": "model"}]})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if key and self.headers.get("Authorization", "") != f"Bearer {key}":
                return self._send(401, {"error": "unauthorized"})
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                msgs = req.get("messages") or []
                mx = max(1, min(int(req.get("max_tokens") or 300), 2048))
                with engine.lock:
                    # Free the allocator's cached blocks after every request, and retry once after an out-of-memory. Without
                    # this the process crept from 78 to 87 GiB over about 1,000 requests and a long prompt then failed with a
                    # 7.5 GiB allocation, which ended an evaluation run part-way.
                    try:
                        out = engine.complete(msgs, mx)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        _log("out of memory on a request: cache emptied, retrying once")
                        out = engine.complete(msgs, mx)
                    finally:
                        torch.cuda.empty_cache()
                return self._send(200, out)
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                _log(f"out of memory on a request: {str(e)[:160]}")
                return self._send(500, {"error": "out of memory"})
            except Exception as e:  # noqa: BLE001
                _log(f"request failed: {type(e).__name__}: {str(e)[:300]}")
                return self._send(500, {"error": f"{type(e).__name__}"})
    return H


def serve_forever(model, model_dir, load_adapter_weights=None):
    """Called by the launcher in place of returning the model to the trainer. Never returns."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    adapter = os.environ.get("SERVE_ADAPTER", "none")
    if adapter and adapter != "none":
        if load_adapter_weights is None:
            raise RuntimeError("an adapter was asked for but the trainer's adapter loader was not passed in")
        load_adapter_weights(model, Path(adapter), "native", lambda *a, **k: _log(f"adapter: {a} {k}"))
        nz = sum(1 for n, p in model.named_parameters() if n.endswith("lora_B") and float(p.detach().abs().max()) > 0)
        tot = sum(1 for n, p in model.named_parameters() if n.endswith("lora_B"))
        _log(f"adapter {adapter}: {nz} of {tot} lora_B matrices are non-zero")
        if nz == 0:
            raise RuntimeError("adapter loaded but every lora_B is zero: refusing to serve a silent no-op")
    else:
        nz = sum(1 for n, p in model.named_parameters() if n.endswith("lora_B") and float(p.detach().abs().max()) > 0)
        _log(f"no adapter: stock model ({nz} non-zero lora_B matrices, must be 0)")
        if nz != 0:
            raise RuntimeError("stock serving asked for but some lora_B is non-zero")
    model.eval()
    eng = Engine(model, tok)
    key = ""
    kf = os.path.expanduser(os.environ.get("SERVE_KEY_FILE", ""))
    if kf and os.path.exists(kf):
        key = open(kf).read().strip()
    port = int(os.environ.get("SERVE_PORT", "8006"))
    hosts = [h for h in os.environ.get("SERVE_HOSTS", "127.0.0.1").split(",") if h]
    servers = []
    for h in hosts:
        try:
            s = ThreadingHTTPServer((h, port), make_handler(eng, key))
            servers.append(s)
            _log(f"listening on {h}:{port} (key {'set' if key else 'NOT set'})")
        except OSError as e:
            _log(f"could not bind {h}:{port}: {e}")
    if not servers:
        raise RuntimeError("no address could be bound")
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    _log("ready")
    servers[0].serve_forever()
