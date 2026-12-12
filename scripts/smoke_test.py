"""End-to-end check on tiny random models and synthetic data (CPU is enough). Not for results."""
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="nla_smoke_"))
shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir(parents=True)
os.environ.update({"NLA_ROOT": str(ROOT), "NLA_DATA": str(ROOT / "data"), "NLA_OUT": str(ROOT / "outputs"), "SAMPLE_PER_VARIANT": "60",
                   "GEN_PER_VARIANT": "24", "FOCUS_N": "12", "LAYER_PER_VARIANT": "30", "N_ENG": "40", "GRAD_ROWS": "2", "MAX_NEW_TOKENS": "24", "LENS_EPOCHS": "2", "LENS_TOKENS": "256", "TRACER_PASSAGES": "1",
                   "SAE_REPO": str(ROOT / "sae"), "SAE_PATH": "layer_{layer}/params.safetensors", "TOKENIZERS_PARALLELISM": "false"})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from nla_mling import config as C  # noqa: E402

rng = random.Random(0)
POOLS = {"Latin": "abcdefghijklmnopqrstuvwxyz", "Cyrillic": "".join(chr(c) for c in range(0x430, 0x450)),
         "Arabic": "".join(chr(c) for c in range(0x627, 0x64B)), "Devanagari": "".join(chr(c) for c in range(0x915, 0x93A)) + "ािीुेो",
         "Bengali": "".join(chr(c) for c in range(0x995, 0x9BA)), "Tamil": "".join(chr(c) for c in range(0xB95, 0xBBA)),
         "Sinhala": "".join(chr(c) for c in range(0xD9A, 0xDC7)), "Han": "".join(chr(c) for c in range(0x4E00, 0x4E00 + 200)),
         "Japanese": "".join(chr(c) for c in range(0x3041, 0x3094)), "Hangul": "".join(chr(c) for c in range(0xAC00, 0xAC00 + 200))}
CHAT = "{% for m in messages %}<|user|>{{ m['content'] }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
SPECIAL = ["<|endoftext|>", "<|user|>", "<|end|>", "<|assistant|>", "<bos>"]


def passages():
    out = {}
    for v, (_, scr, _) in C.VARIANTS.items():
        pool = POOLS[scr]
        ps = {}
        for p in range(100):
            sents = []
            for s in range(3):
                r = random.Random(p * 10 + s)
                n = r.randint(4, 6)
                words = ["".join(rng.choice(pool) for _ in range(rng.randint(2, 6))) for _ in range(n)]
                sents.append(("" if v.startswith(("zho", "jpn")) else " ").join(words) + ".")
            ps[p] = sents
        out[v] = ps
    return out


def tokenizer(kind, texts):
    if kind == "qwen":
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=3000, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    else:
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")
        tk.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first")
        tr = trainers.BpeTrainer(vocab_size=3000, special_tokens=SPECIAL)
    extra = ["<explanation>", "</explanation>", "The final token is", "§", '"', "“", "”", "Hindi English Bengali Russian Tamil Arabic Chinese"]
    tk.train_from_iterator(texts + extra * 50, tr)
    if kind == "gemma":
        tk.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", tk.token_to_id("<bos>"))])
    t = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                bos_token="<bos>" if kind == "gemma" else None, additional_special_tokens=SPECIAL[1:4])
    t.chat_template = CHAT
    return t


def models_for(kind, tok, d=64, layers=4):
    from transformers import (Gemma3Config, Gemma3ForCausalLM, Gemma3ForConditionalGeneration, Gemma3TextConfig, Gemma3TextModel,
                              Qwen2Config, Qwen2ForCausalLM, Qwen2Model, SiglipVisionConfig)
    n = len(tok)
    V = n + 37
    if kind == "qwen":
        cfg = Qwen2Config(vocab_size=V, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=2048, tie_word_embeddings=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        return Qwen2ForCausalLM(cfg), Qwen2ForCausalLM(cfg), Qwen2Model(cfg)
    tc = Gemma3TextConfig(vocab_size=V, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=16, sliding_window=32, max_position_embeddings=2048, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                          bos_token_id=tok.bos_token_id)
    vc = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)
    full = Gemma3Config(text_config=tc.to_dict(), vision_config=vc.to_dict(), mm_tokens_per_image=4, image_token_index=n - 1, boi_token_index=n - 2,
                        eoi_token_index=n - 3)
    return Gemma3ForConditionalGeneration(full), Gemma3ForCausalLM(tc), Gemma3ForCausalLM(tc)


def build(model, kind, data):
    from nla_mling.fragment import word_index
    texts = [s for v in data.values() for p in v.values() for s in p]
    tok = tokenizer(kind, texts)
    base, av, ar = models_for(kind, tok)
    torch.manual_seed(1)
    root = ROOT / "models" / model
    L = 2
    probe = "Explain the vector <<§>> now."
    ids = tok.apply_chat_template([{"role": "user", "content": probe}], tokenize=True, add_generation_prompt=True)
    pos = next(i for i, t in enumerate(ids) if tok.decode([t]).strip() == "§")
    meta = {"extraction_layer_index": L, "d_model": base.config.get_text_config().hidden_size,
            "tokens": {"injection_char": "§", "injection_token_id": ids[pos], "injection_left_neighbor_id": ids[pos - 1], "injection_right_neighbor_id": ids[pos + 1]},
            "prompt_templates": {"av": "Explain the vector <<{injection_char}>> now.", "ar": "Summary: {explanation}\nVector:"},
            "extraction": {"injection_scale": 50.0, "mse_scale": 1.0}}
    for name, m in (("base", base), ("av", av), ("ar", ar)):
        (root / name).mkdir(parents=True, exist_ok=True)
        m.save_pretrained(root / name)
        tok.save_pretrained(root / name)
        if name != "base":
            (root / name / "nla_meta.yaml").write_text(yaml.safe_dump(meta))
    d = meta["d_model"]
    save_file({"weight": torch.randn(d, d) * 0.1}, root / "ar" / "value_head.safetensors")
    C.MODELS[model].update({"base": str(root / "base"), "av": str(root / "av"), "ar": str(root / "ar")})
    if kind == "gemma":
        for l in (L, L // 2):
            p = ROOT / "sae" / f"layer_{l}"
            p.mkdir(parents=True, exist_ok=True)
            n = 128
            save_file({"W_enc": torch.randn(d, n) * 0.2, "b_enc": torch.zeros(n), "threshold": torch.full((n,), 0.1), "W_dec": torch.randn(n, d) * 0.2,
                       "b_dec": torch.zeros(d)}, p / "params.safetensors")
    offset = 1 if kind == "gemma" else 0
    out = C.DATA / "greedy" / model
    out.mkdir(parents=True, exist_ok=True)
    for v, ps in data.items():
        cjk = v.startswith(("zho", "jpn"))
        ex, rec, sen = [], [], []
        for p, sents in ps.items():
            text = ("" if cjk else " ").join(sents)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            tids, off = enc.input_ids, enc.offset_mapping
            w, fin, pieces, pidx = word_index(tok, tids, cjk)
            bounds, c = [], 0
            for s in sents:
                bounds.append(c + len(s))
                c += len(s) + (0 if cjk else 1)
            for i, t in enumerate(tids):
                si = next(k for k, b in enumerate(bounds) if off[i][0] < b or k == len(bounds) - 1)
                ex.append({"variant": v, "passage_id": p, "token_index": i, "position": offset + i, "token": tok.decode([t]), "token_id": t, "word_index": w[i],
                           "pieces": pieces[i], "piece_index": pidx[i], "word_final": fin[i], "sentence_index": si, "sentence_aligned": True,
                           "char_span": list(off[i]), "explanation": "<explanation>A short text.</explanation>", "explanation_complete": True})
                rec.append({"passage_id": p, "token_index": i, "mse": float(np.random.rand() * C.MODELS[model]["denom"]), "cosine": 0.5})
            for k, s in enumerate(sents):
                sen.append({"passage_id": p, "sentence_index": k, "aligned": True, "text": s, "tokens": len(tok(s).input_ids)})
        for name, rows in (("explanations", ex), ("reconstructions", rec), ("sentences", sen)):
            with open(out / f"{name}_{v}.jsonl", "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return tok


def generation_matches_hf(model):
    from nla_mling.models import Verbalizer
    av = Verbalizer(C.MODELS[model])
    av.model.generation_config.repetition_penalty = 1.3
    av.processors = av._generation_processors()
    vec = torch.randn(3, av.d)
    ours = av.explain(vec, max_new=12)
    emb = av.inject(vec)
    hf = av.model.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long), max_new_tokens=12, do_sample=False,
                           pad_token_id=av.pad, eos_token_id=list(av.eos))
    theirs = [av.tok.decode([t for t in g.tolist() if t not in av.eos and t != av.pad], skip_special_tokens=True) for g in hf]
    ok = [a == b for a, b in zip(ours, theirs)]
    print(f"{model}: custom generation equals HF generate: {ok}")
    assert all(ok), (ours, theirs)


LANGS = ["Hindi", "English", "Bengali", "Russian", "Tamil", "Arabic", "Chinese"]


def install_fake_explanations(data):
    from nla_mling import models as M
    real = M.Verbalizer.explain
    words = {scr: [w for v, ps in data.items() if C.VARIANTS[v][1] == scr for s in ps[0] for w in s.rstrip(".").split()][:30] for scr in POOLS}
    words = {k: v or ["x"] for k, v in words.items()}

    def fake(self, vectors, keys=None, **opts):
        raws = real(self, vectors, keys=keys, **opts)
        out = []
        for i, raw in enumerate(raws):
            r = random.Random(hash(raw) % 10 ** 6 + i)
            scr = r.choice(list(POOLS))
            q = " ".join(r.choice(words[scr]) for _ in range(4))
            out.append(f"<explanation>This is a news passage written in {r.choice(LANGS)} about a temple and a market.\n\n"
                       f"The text: \"{q}\" and then continues.\n\nThe final token is \"{r.choice(words[scr])}\".</explanation>")
        return out
    M.Verbalizer.explain = fake


def main():
    data = passages()
    for model, kind in (("qwen7b", "qwen"), ("gemma12b", "gemma")):
        build(model, kind, data)
        generation_matches_hf(model)
    install_fake_explanations(data)
    from nla_mling import experiments  # noqa: F401
    from nla_mling.pipeline import REGISTRY, Run
    failed = {}
    for model in C.MODELS:
        run = Run(model)
        run.execute(list(REGISTRY))
        failed[model] = sorted(run.failed)
    import subprocess
    subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("reset_reconstructor.py")), "--model", "gemma12b",
                    "--out", str(ROOT / "outputs"), "--apply"], check=True)
    run = Run("gemma12b")
    run.execute(list(REGISTRY))
    failed["gemma12b"] = sorted(set(failed["gemma12b"]) | set(run.failed))
    state = ROOT / "outputs" / "gemma12b" / "state"
    undone = [s.id for e in REGISTRY.values() for s in e.steps if not (state / f"{s.id}.done").exists() and not s.id.startswith("E34")]
    print(f"gemma12b after reconstructor reset: failed {sorted(run.failed) or 'none'}; steps not done: {undone or 'none'}")
    import runpy
    runpy.run_path(str(Path(__file__).with_name("compare.py")), run_name="__main__")
    pngs = list((ROOT / "outputs").rglob("*.png"))
    print(f"\nfigures written: {len(pngs)}")
    expected = {"E34.graphs"}
    for m, f in failed.items():
        print(f"{m}: failed steps: {f or 'none'} (expected without real transcoders: {sorted(expected & set(f))})")
    if any(set(f) - expected for f in failed.values()):
        for m in C.MODELS:
            e = ROOT / "outputs" / m / "logs" / "errors.log"
            if e.exists():
                print(e.read_text()[-6000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
