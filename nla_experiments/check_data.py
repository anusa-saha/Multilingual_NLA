import json
import sys

from . import config as C

NEED = ["passage_id", "token_index", "position", "token", "token_id", "word_index", "pieces", "piece_index", "word_final",
        "sentence_index", "explanation", "explanation_complete", "char_span"]


def check(model):
    src = C.DATA / "greedy" / model
    problems, rows = [], 0
    if not src.exists():
        return [f"{src} does not exist"], 0
    for v in C.VARIANTS:
        for kind in ("explanations", "reconstructions", "sentences"):
            if not (src / f"{kind}_{v}.jsonl").exists():
                problems.append(f"missing {kind}_{v}.jsonl")
        f = src / f"explanations_{v}.jsonl"
        if f.exists():
            with open(f, encoding="utf-8") as h:
                first = json.loads(h.readline())
                n = 1 + sum(1 for _ in h)
            rows += n
            off = first["position"] - first["token_index"]
            want = {"qwen7b": 0, "gemma12b": 1}.get(model)
            if want is not None and off != want:
                problems.append(f"explanations_{v}.jsonl: position - token_index = {off}, expected {want} for {model} (wrong model's files?)")
            miss = [k for k in NEED if k not in first]
            if miss:
                problems.append(f"explanations_{v}.jsonl lacks fields {miss}")
        r = src / f"reconstructions_{v}.jsonl"
        if r.exists():
            with open(r, encoding="utf-8") as h:
                first = json.loads(h.readline())
            miss = [k for k in ("passage_id", "token_index", "mse") if k not in first]
            if miss:
                problems.append(f"reconstructions_{v}.jsonl lacks fields {miss}")
    return problems, rows


def main():
    ok = True
    for m in (sys.argv[1:] or list(C.MODELS)):
        problems, rows = check(m)
        print(f"{m}: {rows:,} explanation rows in {C.DATA / 'greedy' / m}")
        for p in problems:
            print(f"  problem: {p}")
        ok &= not problems
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
