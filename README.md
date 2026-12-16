# Lost in Translation: Measuring Cross-Lingual Semantic Degradation in Natural Language Autoencoders

Natural language autoencoders (NLAs) describe a language model's residual-stream activations in English (activation verbalizer, AV) and rebuild the activation from that description (activation reconstructor, AR). This repository tests the released NLAs of **Qwen2.5-7B**, **Gemma-3-12B** and **Llama-3.3-70B** on parallel text in up to 31 language variants (Belebele) and 13 languages (FLORES+). It contains:

- every per-token description and reconstruction used in the paper;
- the token-level human annotation of FLORES+;
- the pipeline for the mechanistic experiments of Section 4 and Appendix G, together with their tables and plots.

---

## Repository layout

```
.
├── nla_experiments/            Python package
│   ├── nla_belebele.py         per-token AV descriptions + AR reconstructions on Belebele
│   ├── run.py                  entry point for the mechanistic experiments
│   ├── pipeline.py             experiment registry, resumable steps, job cache
│   ├── config.py               models, variants, sample sizes (overridable by env vars)
│   ├── models.py               base model, verbalizer, reconstructor wrappers
│   ├── text.py                 description parsing and readings (quotes, scripts, language names, lexicon flags)
│   ├── evaluate.py             passage-clustered intervals and paired deltas
│   ├── data.py, fragment.py, linalg.py, sae.py, plots.py, check_data.py
│   └── experiments/            one module per group of experiments (see the index below)
├── scripts/
│   ├── download_models.sh      base models, NLA checkpoints and Gemma Scope 2 SAEs
│   ├── run_all.sh              both models, all experiments, then the cross-model comparison
│   ├── run_one.sh              one model, with any run.py flags
│   ├── smoke_test.py           end-to-end run on tiny random models (CPU; not for results)
│   ├── compare.py              Qwen-vs-Gemma comparison plots → outputs/compare/
│   ├── replication_divergence.py   regenerated vs released baseline descriptions
│   └── reset_reconstructor.py  invalidates every step that depends on the reconstructor
├── data/
│   ├── greedy/{qwen7b,gemma12b}/   Belebele, 31 variants: explanations_*, reconstructions_*, sentences_*  (2.9 GB)
│   ├── output_llama/               Llama-3.3-70B descriptions on the 464-passage subset, 31 variants  (112 MB)
│   └── flores_annotation/{qwen,gemma}/<language>/sentence_<id>.json   human annotation  (31 MB)
├── outputs/
│   ├── qwen7b/, gemma12b/      results of S00 and E01–E45, plus FLORES+ results (NLAQwen/, NLAGemma/)
│   └── compare/                cross-model plots
└── requirements.txt
```

The full repository is about 8 GB, most of it per-token descriptions. To get only the code, clone with `--depth 1` and use a sparse checkout of `nla_experiments/` and `scripts/`.

---

## Models and checkpoints

All checkpoints are used as released, without further training.

| NLA | Base model | Verbalizer (AV) | Reconstructor (AR) | Layer read |
|---|---|---|---|---|
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | `kitft/nla-qwen2.5-7b-L20-av` | `kitft/nla-qwen2.5-7b-L20-ar` | 20 of 28 |
| Gemma-3-12B | `google/gemma-3-12b-it` | `kitft/nla-gemma3-12b-L32-av` | `kitft/nla-gemma3-12b-L32-ar` | 32 of 48 |
| Llama-3.3-70B | `meta-llama/Llama-3.3-70B-Instruct` | `kitft/Llama-3.3-70B-NLA-L53-av` | `kitft/Llama-3.3-70B-NLA-L53-ar` | 53 of 80 |

The Llama descriptions were obtained through the NLA hosted on Neuronpedia and are provided as data only. The Gemma experiments `E10`, `E18`, `E34` and `E41` also use Gemma Scope 2 SAEs and transcoders.

---

### Output layout

```
outputs/<model>/
├── S00/, E01/ … E45/
│   ├── tables/     CSV/JSON tables behind the paper's numbers
│   ├── plots/      PNG plus the JSON the plot was drawn from
│   └── data/       intermediate rows (where an experiment keeps them)
├── jobs/<EXX>/     generated descriptions (*.expl.json), their inputs (*.rows.json) and readings (*.scored.json)
├── NLAQwen/ or NLAGemma/
│   ├── outputs/<model>/        FLORES+ descriptions and reconstructions, 13 languages
│   ├── av_mech/<model>/        verbalizer internals on FLORES+ (App. G.7)
│   └── ablation/, choose_k/, plnd/, av_plnd/
├── state/          step markers (*.done)
├── logs/           run.log, errors.log
└── cache/          token tables (parquet), rebuilt on demand
```

---

## Data formats

All files are UTF-8 JSON Lines. Token 0 is excluded from every rate in the paper, because every NLA writes a fixed text there.

**`data/greedy/<model>/explanations_<variant>.jsonl`**: one row per token.
- Identifiers: `variant`, `passage_id` (Belebele 0–99), `token_index`, `position`, `token`, `token_id`, `char_span`.
- Word structure: `word_index`, `pieces`, `piece_index`, `word_final`.
- Sentence structure: `sentence_index`, `sentence_token_index`, `sentence_final`, `sentence_aligned`, `sentence_length`.
- Description: `explanation`, `explanation_complete`, `num_tokens`, `decoding`, `early` (position below 50, which the NLA did not see in training).

**`reconstructions_<variant>.jsonl`**: the same keys plus `mse`, `cosine`, `fve` and `within_baseline_mse`. FVE = 1 − mse / mse₀, with mse₀ = 0.7335 (Qwen) and 0.0302 (Gemma).

**`sentences_<variant>.jsonl`**: one row per sentence, with `text`, `aligned` and the list of its tokens' descriptions.

**`data/output_llama/<variant>.jsonl`**: `passage_id`, `position`, `token`, `token_id`, `explanation`, `mse`, `cosine_similarity`, `l2_norm`. Covers 464 passages (86 passage ids) of the 31 variants. Llama outputs come with a reconstruction cosine but no FVE.

**FLORES+** (`outputs/<model>/NLA*/outputs/<model>/`): `explanations_<Language>.jsonl` and `reconstructions_<Language>.jsonl` for devtest sentences 0–99 in English, Spanish, French, Portuguese, Russian, Arabic, Chinese, Japanese, Korean, Bengali, Hindi, Marathi and Tamil.

### Human annotation

`data/flores_annotation/{qwen,gemma}/<language>/sentence_<id>.json` holds one record per FLORES+ sentence: 2 models × 13 languages × 100 sentences = 2,600 records covering 149,514 tokens. Each record has seven blocks:

| Block | Contents |
|---|---|
| `metadata` | target sentence, number of tokens, languages that appear in the descriptions |
| `tokenization_analysis` | whole-word tokens and groups of pieces that form one word |
| `faithfulness_categorization` | every token in one bucket: `verbatim` (3), `faithful_anticipatory` (2.5), `faithful_semantic` (2.5), `faithful_syntax` (2), `partially_faithful_or_minor_drift` (1), `completely_unfaithful` (0) |
| `setting_and_topic` | off-domain genre in the frame paragraph, off-topic jumps |
| `anticipation_and_drifts_related_phenomena` | early anticipation, split-word completions, corrections, subject and co-hyponym drift |
| `writing_defects` | language switches, cross-script garbling, reduplication |
| `framing_and_bias` | unsupported mentions by axis, language misnaming, male-default pronouns, invented quotes, negative tone |

Token positions are the `token_index` values of the descriptions. A token *drifts* when it scores 0 or 1. Appendix D of the paper gives the rules and the agreement study.

---

## Licences

- Base models: Qwen2.5-7B-Instruct (Apache 2.0), Gemma-3-12B-it (Gemma Terms of Use), Llama-3.3-70B-Instruct (Llama 3.3 Community License).
- NLA checkpoints: each carries the licence of its base model; the NLA reference code is Apache 2.0.
- Belebele and FLORES+ are CC BY-SA 4.0. The descriptions, reconstructions and annotations in `data/` and `outputs/` quote source text, so they are released under CC BY-SA 4.0.

Descriptions are model outputs. They contain regional, religious and gendered content that is not in the source text; the paper reports this content in order to document it.

