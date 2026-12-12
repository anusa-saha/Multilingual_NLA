import gc
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from . import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if C.GPU_FRACTION < 1:
        torch.cuda.set_per_process_memory_fraction(C.GPU_FRACTION)


def free():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def fetch(repo, filename):
    if Path(repo).is_dir():
        return str(Path(repo) / filename)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


def load_meta(repo):
    return yaml.safe_load(Path(fetch(repo, "nla_meta.yaml")).read_text())


def normalize(v, scale):
    v = v.float()
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12) * scale


def text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def find_layers(model):
    n = text_config(model).num_hidden_layers
    best = None
    for name, module in model.named_modules():
        layers = getattr(module, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) == n and hasattr(layers[0], "self_attn"):
            if best is None or name.count(".") > best[0].count("."):
                best = (name, module)
    if best is None:
        raise RuntimeError("decoder layers not found")
    return best[1].layers, best[1]


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def oom_safe(fn):
    caps = {}

    def run(self, items, *args, **kwargs):
        cap = caps.get("cap")
        if cap and len(items) > cap:
            parts = [run(self, items[i:i + cap], *args, **kwargs) for i in range(0, len(items), cap)]
            return [x for p in parts for x in p]
        try:
            return fn(self, items, *args, **kwargs)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if not is_oom(e) or len(items) <= 1:
                raise
            free()
            caps["cap"] = max(1, len(items) // 2)
            print(f"{fn.__name__}: out of memory at batch {len(items)}, retrying with {caps['cap']}", flush=True)
            return run(self, items, *args, **kwargs)

    run.__name__ = fn.__name__
    return run


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _replace(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def rms_scale(norm_module):
    w = norm_module.weight.float()
    return (1 + w) if "Gemma" in type(norm_module).__name__ else w


def rms_eps(norm_module):
    return getattr(norm_module, "eps", getattr(norm_module, "variance_epsilon", 1e-6))


class LM:
    def setup(self, model):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.layers, parent = find_layers(model)
        self.final_norm = getattr(parent, "norm", None)
        cfg = text_config(model)
        self.cfg = cfg
        self.d = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or self.d // self.n_heads
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.gemma = "gemma" in cfg.model_type

    @property
    def n_layers(self):
        return len(self.layers)

    def unembed(self):
        return self.model.get_output_embeddings().weight

    @property
    def vocab_out(self):
        return self.unembed().shape[0]

    def logits_from_resid(self, h):
        x = self.final_norm(h.to(DTYPE))
        z = self.model.get_output_embeddings()(x).float()
        return torch.tanh(z / self.softcap) * self.softcap if self.softcap else z

    @contextmanager
    def edits(self, mapping):
        hs = [self.layers[l].register_forward_hook((lambda f: lambda m, i, o: _replace(o, f(_out(o))))(fn))
              for l, fn in (mapping or {}).items()]
        try:
            yield
        finally:
            for h in hs:
                h.remove()

    def edit(self, layer, fn):
        return self.edits({layer: fn})

    @contextmanager
    def capture(self, layers, store, where="out", detach=True):
        keep = (lambda x: x.detach()) if detach else (lambda x: x)
        hs = []
        for l in layers:
            layer = self.layers[l]
            if where == "out":
                hs.append(layer.register_forward_hook((lambda l: lambda m, i, o: store.__setitem__(l, keep(_out(o))))(l)))
            elif where == "in":
                hs.append(layer.register_forward_pre_hook(
                    (lambda l: lambda m, a, kw: store.__setitem__(l, keep(a[0] if a else kw["hidden_states"])))(l), with_kwargs=True))
            elif where == "heads":
                hs.append(layer.self_attn.o_proj.register_forward_pre_hook((lambda l: lambda m, a: store.__setitem__(l, keep(a[0])))(l)))
            elif where == "attn_out":
                hs.append(layer.self_attn.o_proj.register_forward_hook((lambda l: lambda m, i, o: store.__setitem__(l, keep(o)))(l)))
            elif where == "mlp":
                hs.append(layer.mlp.down_proj.register_forward_pre_hook((lambda l: lambda m, a: store.__setitem__(l, keep(a[0])))(l)))
            elif where == "attn_weights":
                hs.append(layer.self_attn.register_forward_hook((lambda l: lambda m, i, o: store.__setitem__(l, o[1]))(l)))
            else:
                raise ValueError(where)
        try:
            yield store
        finally:
            for h in hs:
                h.remove()

    @contextmanager
    def ablate_heads(self, heads, means):
        hs = []
        for l, idx in heads.items():
            idx = list(idx)
            if not idx:
                continue
            mean = means[l].to(DEVICE)
            cols = torch.cat([torch.arange(h * self.head_dim, (h + 1) * self.head_dim) for h in idx]).to(DEVICE)

            def pre(m, a, cols=cols, mean=mean):
                x = a[0].clone()
                x[..., cols] = mean[cols].to(x.dtype)
                return (x,)
            hs.append(self.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
        try:
            yield
        finally:
            for h in hs:
                h.remove()

    def head_contributions(self, layer, heads_in, attn_out):
        """Per-head additions to the residual stream at one layer; exact for Qwen, exact given the norm scale for Gemma."""
        W = self.layers[layer].self_attn.o_proj.weight.float()
        x = heads_in.float().view(*heads_in.shape[:-1], self.n_heads, self.head_dim)
        contrib = torch.einsum("...hk,dhk->...hd", x, W.view(W.shape[0], self.n_heads, self.head_dim))
        post = getattr(self.layers[layer], "post_attention_layernorm", None)
        if self.gemma and post is not None:
            r = attn_out.float().pow(2).mean(-1, keepdim=True).add(rms_eps(post)).rsqrt()
            contrib = contrib * (r.unsqueeze(-2) * rms_scale(post))
        return contrib

    def dla_vector(self, resid_final, target_dirs):
        """Direction that turns a residual contribution into its share of the target logit (final norm linearised)."""
        g = rms_scale(self.final_norm)
        r = resid_final.float().pow(2).mean(-1, keepdim=True).add(rms_eps(self.final_norm)).rsqrt()
        return target_dirs.float() * g * r


class Base(LM):
    def __init__(self, spec, layer, attn=None):
        self.tok = AutoTokenizer.from_pretrained(spec["base"])
        self.tok.padding_side = "right"
        kw = {"dtype": DTYPE, "device_map": DEVICE}
        if attn:
            kw["attn_implementation"] = attn
        self.setup(AutoModelForCausalLM.from_pretrained(spec["base"], **kw))
        self.L = layer
        self.bs = spec["batch"]["base"]
        self.pbs = spec["batch"]["patch"]
        plain = self.tok("a", add_special_tokens=False).input_ids
        wrapped = self.tok("a", add_special_tokens=True).input_ids
        start = wrapped.index(plain[0])
        self.prefix, self.suffix = wrapped[:start], wrapped[start + len(plain):]
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    @property
    def offset(self):
        return len(self.prefix)

    def wrap(self, ids):
        return self.prefix + [int(x) for x in ids]

    def _pad(self, seqs):
        w = max(len(s) for s in seqs)
        ids = torch.tensor([s + [self.pad] * (w - len(s)) for s in seqs], device=DEVICE)
        mask = torch.tensor([[1] * len(s) + [0] * (w - len(s)) for s in seqs], device=DEVICE)
        return ids, mask

    def map(self, seqs, layers, fn, where="out", edits=None, bs=None, extra=None):
        """Run sequences in length-sorted batches, capture layers, and call fn(batch_rows, store, ids, mask) -> list per row."""
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        items = [(i, seqs[i], None if extra is None else extra[i]) for i in order]
        out = [None] * len(seqs)
        for b in chunks(items, bs or self.bs):
            for (i, _, _), r in zip(b, self._map_batch(b, tuple(layers), fn, where, edits)):
                out[i] = r
        return out

    @oom_safe
    @torch.no_grad()
    def _map_batch(self, items, layers, fn, where, edits):
        ids, mask = self._pad([s for _, s, _ in items])
        store = {}
        ed = edits(items) if callable(edits) else edits
        with self.capture(layers, store, where), self.edits(ed):
            self.model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False)
        return fn(items, store, ids, mask)

    def hidden(self, seqs, layers, positions=None, edits=None, dtype=torch.float32):
        def fn(items, store, ids, mask):
            res = []
            for j, (_, s, pos) in enumerate(items):
                pos = list(range(len(s))) if pos is None else list(pos)
                res.append({l: store[l][j, pos].to(dtype).cpu() for l in layers})
            return res
        return self.map(seqs, layers, fn, edits=edits, extra=positions)

    def token_logprobs(self, seqs, lens_layers=(), edits=None):
        """Per position: log-prob of the true next token and argmax, from the last layer and any lens layers (logit lens)."""
        last = self.n_layers - 1
        layers = tuple(sorted(set(lens_layers) | {last}))

        def fn(items, store, ids, mask):
            res = []
            for j, (_, s, _) in enumerate(items):
                n = len(s) - 1
                tgt = ids[j, 1:n + 1]
                r = {}
                for l in layers:
                    lp, top = [], []
                    for a in range(0, n, 256):
                        z = self.logits_from_resid(store[l][j, a:min(n, a + 256)]).log_softmax(-1)
                        lp.append(z.gather(-1, tgt[a:a + 256, None]).squeeze(-1))
                        top.append(z.argmax(-1))
                    r[l] = (torch.cat(lp).cpu(), torch.cat(top).cpu())
                res.append(r)
            return res
        return self.map(seqs, layers, fn, edits=edits)

    def next_dist(self, seqs, patches=None):
        """Next-token log-probs after each sequence's last token; patches[i] = {layer: (position, vector)} replaces the residual."""
        last_layer = self.n_layers - 1

        def edits(items):
            layers = sorted({l for _, _, p in items if p for l in p})
            mapping = {}
            for l in layers:
                rows = [(j, p[l][0], p[l][1]) for j, (_, _, p) in enumerate(items) if p and l in p]

                def f(h, rows=rows):
                    h = h.clone()
                    for j, pos, v in rows:
                        h[j, pos] = v.to(h.device, h.dtype)
                    return h
                mapping[l] = f
            return mapping

        def fn(items, store, ids, mask):
            last = mask.sum(1) - 1
            h = store[last_layer][torch.arange(len(items), device=DEVICE), last]
            return list(self.logits_from_resid(h).log_softmax(-1).cpu())
        return torch.stack(self.map(seqs, (last_layer,), fn, edits=edits, extra=patches))

    @torch.no_grad()
    def patch_generate(self, prompt, layer, pos, vectors, steps=6):
        """Patchscope: same prompt for every row, residual at (layer, pos) replaced by each vector, greedy continuation."""
        outs = []
        for b in chunks(list(range(len(vectors))), self.pbs):
            outs.extend(self._patch_gen_batch(b, prompt, layer, pos, vectors, steps))
        return outs

    @oom_safe
    def _patch_gen_batch(self, idx, prompt, layer, pos, vectors, steps):
        B = len(idx)
        v = vectors[idx].to(DEVICE)
        ids = torch.tensor([prompt] * B, device=DEVICE)

        def f(h):
            if h.shape[1] > pos:
                h = h.clone()
                h[:, pos] = v.to(h.dtype)
            return h
        with self.edit(layer, f):
            o = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        past, nxt = o.past_key_values, o.logits[:, -1].argmax(-1)
        gen = [nxt]
        for _ in range(steps - 1):
            o = self.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1].argmax(-1)
            gen.append(nxt)
        g = torch.stack(gen, 1).tolist()
        return [self.tok.decode(x, skip_special_tokens=True) for x in g]


class Verbalizer(LM):
    def __init__(self, spec, repo=None):
        repo = repo or spec["av"]
        self.meta = load_meta(repo)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.setup(AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPE, device_map=DEVICE))
        self.bs = spec["batch"]["av"]
        self.gbs = spec["batch"]["grad"]
        self.scale = self.meta["extraction"]["injection_scale"]
        t = self.meta["tokens"]
        content = self.meta["prompt_templates"]["av"].format(injection_char=t["injection_char"])
        ids = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           add_generation_prompt=True, return_dict=True)["input_ids"]
        self.slot = next(i for i in range(1, len(ids) - 1) if ids[i] == t["injection_token_id"]
                         and ids[i - 1] == t["injection_left_neighbor_id"] and ids[i + 1] == t["injection_right_neighbor_id"])
        self.prompt_ids = ids
        self.P = len(ids)
        with torch.no_grad():
            self.prompt = self.model.get_input_embeddings()(torch.tensor([ids], device=DEVICE))
        self.stop = "</explanation>"
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
        self.eos = set(eos) | ({self.tok.eos_token_id} if self.tok.eos_token_id is not None else set())
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        vocab_text = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.maybe_stop = {i for i, s in enumerate(vocab_text) if s and (">" in s or "<" in s)}
        self.processors = self._generation_processors()

    def _generation_processors(self):
        """Logits processors that Hugging Face generate would apply from the model's generation_config (greedy path)."""
        from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor
        gc = self.model.generation_config
        procs = []
        if getattr(gc, "repetition_penalty", None) not in (None, 1.0):
            procs.append(RepetitionPenaltyLogitsProcessor(float(gc.repetition_penalty)))
        if getattr(gc, "no_repeat_ngram_size", None):
            procs.append(NoRepeatNGramLogitsProcessor(int(gc.no_repeat_ngram_size)))
        for name in ("encoder_repetition_penalty", "bad_words_ids", "min_new_tokens", "min_length", "sequence_bias", "suppress_tokens", "begin_suppress_tokens"):
            val = getattr(gc, name, None)
            if val not in (None, 1.0, 0, [], {}):
                print(f"warning: generation_config.{name}={val} is not reproduced by the custom decoding loop", flush=True)
        return procs

    def inject(self, vectors):
        e = self.prompt.expand(len(vectors), -1, -1).clone()
        e[:, self.slot] = normalize(vectors.to(DEVICE), self.scale).to(e.dtype)
        return e

    @staticmethod
    def parse(raw):
        m = re.search(r"<explanation>(.*?)(</explanation>|$)", raw, re.DOTALL)
        return (m.group(1).strip() if m else raw.strip()), ("<explanation>" in raw and "</explanation>" in raw)

    def explain(self, vectors, keys=None, **opts):
        vectors = vectors.float()
        items = [(vectors[i], None if keys is None else keys[i]) for i in range(len(vectors))]
        out = []
        for b in chunks(items, max(1, self.bs // 2) if opts.get("cfg") else self.bs):
            out.extend(self._explain_batch(b, **opts))
        return out

    @oom_safe
    @torch.no_grad()
    def _explain_batch(self, items, steer=None, cfg=None, null=None, processor=None, sample=False,
                       temperature=1.0, max_new=C.MAX_NEW_TOKENS, ablate=None, seed=None):
        B = len(items)
        vectors = torch.stack([v for v, _ in items])
        keys = [k for _, k in items]
        embeds = self.inject(vectors)
        if cfg:
            nv = null.float()
            embeds = torch.cat([embeds, self.inject(nv.expand(B, -1) if nv.dim() == 1 else nv)])
        gen = None
        if sample:
            gen = torch.Generator(device=DEVICE)
            gen.manual_seed(C.SEED if seed is None else int(seed))
        ctx = []
        if steer:
            layer, vec, alpha = steer
            v = (alpha * vec.float()).to(DEVICE, DTYPE)
            rows = slice(0, B)
            ctx.append(self.edit(layer, lambda h: torch.cat([h[rows] + v, h[B:]]) if h.shape[1] == 1 else h))
        if ablate:
            ctx.append(self.ablate_heads(*ablate))
        with _stack(ctx):
            o = self.model(inputs_embeds=embeds, use_cache=True, logits_to_keep=1)
            past, logits = o.past_key_values, o.logits[:, -1].float()
            gen_ids = [[] for _ in range(B)]
            done = [False] * B
            seq = torch.zeros(B, 0, dtype=torch.long, device=DEVICE)
            for step in range(max_new):
                lg = logits[:B] + cfg * (logits[:B] - logits[B:]) if cfg else logits
                for proc in self.processors:
                    lg = proc(seq, lg)
                if processor is not None:
                    lg = processor(step, gen_ids, lg, keys)
                if sample:
                    nxt = torch.multinomial((lg / temperature).softmax(-1), 1, generator=gen).squeeze(-1)
                else:
                    nxt = lg.argmax(-1)
                nl = nxt.tolist()
                for i in range(B):
                    if done[i]:
                        nl[i] = self.pad
                        continue
                    gen_ids[i].append(nl[i])
                    if nl[i] in self.eos or (nl[i] in self.maybe_stop and self.stop in self.tok.decode(gen_ids[i][-8:])):
                        done[i] = True
                if all(done):
                    break
                nxt = torch.tensor(nl, device=DEVICE)
                seq = torch.cat([seq, nxt[:, None]], 1)
                o = self.model(input_ids=(torch.cat([nxt, nxt]) if cfg else nxt)[:, None], past_key_values=past, use_cache=True)
                past, logits = o.past_key_values, o.logits[:, -1].float()
        return [self.tok.decode([t for t in g if t not in self.eos], skip_special_tokens=True) for g in gen_ids]

    def encode_targets(self, raws):
        enc = self.tok(list(raws), add_special_tokens=False, return_offsets_mapping=True)
        n = max(C.MAX_NEW_TOKENS, 200) + 56
        return [ids[:n] for ids in enc.input_ids], [[tuple(o) for o in off[:n]] for off in enc.offset_mapping]

    def forced(self, vectors, raws, grad=False, slot_embeds=None, max_targets=None):
        """Teacher-forced inputs over the raw generations. Logits at content[i][j] predict targets[i][j]."""
        targets, offsets = self.encode_targets(raws)
        if max_targets:
            targets, offsets = [t[:max_targets] for t in targets], [o[:max_targets] for o in offsets]
        targets = [t if t else [self.pad] for t in targets]
        w = max(len(t) for t in targets)
        ids = torch.tensor([t + [self.pad] * (w - len(t)) for t in targets], device=DEVICE)
        mask = torch.cat([torch.ones(len(targets), self.P, dtype=torch.long, device=DEVICE),
                          torch.tensor([[1] * len(t) + [0] * (w - len(t)) for t in targets], device=DEVICE)], 1)
        emb = self.inject(vectors) if slot_embeds is None else slot_embeds
        if grad and slot_embeds is None:
            emb = emb.detach().requires_grad_(True)
        full = torch.cat([emb, self.model.get_input_embeddings()(ids)], 1)
        content = [list(range(self.P - 1, self.P - 1 + len(t))) for t in targets]
        return {"embeds": full, "mask": mask, "content": content, "targets": targets, "offsets": offsets, "slot": emb}

    def run(self, f, layers=(), where="out", detach=True):
        """Forward a forced batch; returns captured tensors by layer plus 'last' (final-layer residual, pre-norm)."""
        last_store, store = {}, {}
        last = self.n_layers - 1
        with self.capture([last], last_store, "out", detach), self.capture(layers, store, where, detach):
            self.model(inputs_embeds=f["embeds"], attention_mask=f["mask"], logits_to_keep=1, use_cache=False)
        store["last"] = last_store[last]
        return store

    def logprob_and_kl(self, vectors, raws, null):
        items = [(vectors[i], raws[i]) for i in range(len(raws))]
        out = []
        for b in chunks(items, max(1, self.bs // 4)):
            out.extend(self._lpkl_batch(b, null))
        return out

    @oom_safe
    @torch.no_grad()
    def _lpkl_batch(self, items, null):
        vectors = torch.stack([v for v, _ in items])
        raws = [r for _, r in items]
        f = self.forced(vectors, raws)
        fn = self.forced(null.float().expand(len(items), -1), raws)
        sr, sn = self.run(f)["last"], self.run(fn)["last"]
        out = []
        for i in range(len(items)):
            pos = torch.tensor(f["content"][i], device=DEVICE)
            zr = self.logits_from_resid(sr[i, pos]).log_softmax(-1)
            zn = self.logits_from_resid(sn[i, pos]).log_softmax(-1)
            t = torch.tensor(f["targets"][i], device=DEVICE)
            out.append({"logp": zr.gather(-1, t[:, None]).squeeze(-1).cpu(), "logp_null": zn.gather(-1, t[:, None]).squeeze(-1).cpu(),
                        "kl": (zr.exp() * (zr - zn)).sum(-1).cpu(), "offsets": f["offsets"][i], "targets": f["targets"][i]})
        return out


@contextmanager
def _stack(ctxs):
    entered = []
    try:
        for c in ctxs:
            c.__enter__()
            entered.append(c)
        yield
    finally:
        for c in reversed(entered):
            c.__exit__(None, None, None)


def load_backbone(repo):
    """Transformer body of the reconstructor with every checkpoint weight loaded; only the final norm may be absent."""
    from transformers.utils import logging as hf_logging
    ok = {"norm.weight", "model.norm.weight", "lm_head.weight"}
    level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        m, info = AutoModel.from_pretrained(repo, dtype=DTYPE, device_map=DEVICE, output_loading_info=True)
    finally:
        hf_logging.set_verbosity(level)
    if not set(info["missing_keys"]) - ok:
        print(f"reconstructor {repo}: all checkpoint weights loaded ({type(m).__name__})", flush=True)
        return m
    del m
    free()
    full, info = AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPE, device_map=DEVICE, output_loading_info=True)
    missing = set(info["missing_keys"]) - ok
    if missing:
        raise RuntimeError(f"reconstructor {repo}: {len(missing)} weights not found in the checkpoint, e.g. {sorted(missing)[:5]}")
    body = full.get_decoder()
    print(f"reconstructor {repo}: all checkpoint weights loaded ({type(full).__name__} body)", flush=True)
    if getattr(full, "lm_head", None) is not None and full.lm_head.weight.data_ptr() != body.get_input_embeddings().weight.data_ptr():
        full.lm_head = None
    del full
    free()
    return body


class Reconstructor(LM):
    def __init__(self, spec, repo=None):
        repo = repo or spec["ar"]
        self.meta = load_meta(repo)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "right"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        backbone = load_backbone(repo).eval()
        backbone.requires_grad_(False)
        backbone.norm = torch.nn.Identity()
        layers, _ = find_layers(backbone)
        self.backbone, self.layers = backbone, layers
        d = self.meta["d_model"]
        self.d = d
        self.head = torch.nn.Linear(d, d, bias=False, dtype=DTYPE, device=DEVICE)
        self.head.load_state_dict(load_file(fetch(repo, "value_head.safetensors")))
        self.head.requires_grad_(False)
        self.template = self.meta["prompt_templates"]["ar"]
        self.scale = self.meta["extraction"]["mse_scale"]
        self.bs = spec["batch"]["ar"]
        self.gbs = spec["batch"]["grad"]

    def encode(self, texts, offsets=False):
        return self.tok([self.template.format(explanation=t) for t in texts], add_special_tokens=True, padding=True,
                        return_tensors="pt", return_offsets_mapping=offsets).to(DEVICE)

    def reconstruct(self, texts):
        texts = [t or "" for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        res = [None] * len(texts)
        for b in chunks(order, self.bs):
            for i, v in zip(b, self._rec_batch([texts[i] for i in b])):
                res[i] = v
        return torch.stack(res) if res else torch.zeros(0, self.d)

    @oom_safe
    @torch.no_grad()
    def _rec_batch(self, texts):
        enc = self.encode(texts)
        h = self.backbone(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        last = enc.attention_mask.sum(1) - 1
        return list(self.head(h[torch.arange(len(texts), device=DEVICE), last]).float().cpu())

    def from_embeds(self, embeds, mask):
        h = self.backbone(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
        last = mask.sum(1) - 1
        return self.head(h[torch.arange(len(embeds), device=DEVICE), last]).float()


def load_tracer(spec):
    from circuit_tracer import ReplacementModel
    return ReplacementModel.from_pretrained(spec["base"], C.TRANSCODER_SET, backend="nnsight", dtype=DTYPE)


def mse(pred, gold, scale):
    return ((normalize(pred, scale) - normalize(gold, scale)) ** 2).mean(-1)


class Models:
    def __init__(self, spec, layer):
        self.spec, self.layer, self.cur, self.obj = spec, layer, None, None

    def get(self, kind):
        if self.cur == kind:
            return self.obj
        self.release()
        print(f"loading {kind} model", flush=True)
        self.obj = {"base": lambda: Base(self.spec, self.layer), "base_eager": lambda: Base(self.spec, self.layer, attn="eager"),
                    "av": lambda: Verbalizer(self.spec), "ar": lambda: Reconstructor(self.spec), "tracer": lambda: load_tracer(self.spec)}[kind]()
        self.cur = kind
        return self.obj

    def release(self):
        self.obj, self.cur = None, None
        free()
