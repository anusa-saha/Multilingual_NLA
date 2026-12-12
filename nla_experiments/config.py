import os
from pathlib import Path

ROOT = Path(os.environ.get("NLA_ROOT", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("NLA_DATA", ROOT / "data"))
OUT = Path(os.environ.get("NLA_OUT", ROOT / "outputs"))

MODELS = {
    "qwen7b": {
        "base": "Qwen/Qwen2.5-7B-Instruct",
        "av": "kitft/nla-qwen2.5-7b-L20-av",
        "ar": "kitft/nla-qwen2.5-7b-L20-ar",
        "denom": 0.7335,
        "batch": {"base": 32, "av": 192, "ar": 192, "grad": 4, "patch": 256},
        "sae": None,
    },
    "gemma12b": {
        "base": "google/gemma-3-12b-it",
        "av": "kitft/nla-gemma3-12b-L32-av",
        "ar": "kitft/nla-gemma3-12b-L32-ar",
        "denom": 0.0302,
        "batch": {"base": 16, "av": 96, "ar": 96, "grad": 4, "patch": 128},
        "sae": {
            "repo": os.environ.get("SAE_REPO", "google/gemma-scope-2-12b-it"),
            "path": os.environ.get("SAE_PATH", "resid_post_all/layer_{layer}_width_16k_l0_small/params.safetensors"),
        },
    },
}

for _spec in MODELS.values():
    for _k in _spec["batch"]:
        if os.environ.get(f"BATCH_{_k.upper()}"):
            _spec["batch"][_k] = int(os.environ[f"BATCH_{_k.upper()}"])

SEED = 0
TRAINED_POS = 50
MIN_POS = 10
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 200))
SUBSET_PASSAGES = int(os.environ.get("SUBSET_PASSAGES", 10))
TOKEN_STRIDE = int(os.environ.get("TOKEN_STRIDE", 3))
LAYER_PASSAGES = int(os.environ.get("LAYER_PASSAGES", 8))
SAMPLE_PER_VARIANT = int(os.environ.get("SAMPLE_PER_VARIANT", 2000))
GEN_PASSAGES = 20
GEN_PER_VARIANT = int(os.environ.get("GEN_PER_VARIANT", 200))
FOCUS_N = int(os.environ.get("FOCUS_N", 100))
LAYER_PER_VARIANT = int(os.environ.get("LAYER_PER_VARIANT", 300))
N_ENG = int(os.environ.get("N_ENG", 400))
GRAD_ROWS = int(os.environ.get("GRAD_ROWS", 12))
LENS_EPOCHS = int(os.environ.get("LENS_EPOCHS", 8))
LENS_TOKENS = int(os.environ.get("LENS_TOKENS", 2048))
LENS_MEM = float(os.environ.get("LENS_MEM", 4e9))
TRANSCODER_SET = os.environ.get("TRANSCODER_SET", "mwhanna/gemma-scope-2-12b-it/transcoder_all/width_16k_l0_small")
TRACER_PASSAGES = int(os.environ.get("TRACER_PASSAGES", 8))
TRACER_BATCH = int(os.environ.get("TRACER_BATCH", 128))
TRACER_NODES = int(os.environ.get("TRACER_NODES", 4096))
GPU_FRACTION = float(os.environ.get("GPU_FRACTION", 1.0))

VARIANTS = {
    "eng_Latn": ("English", "Latin", "English"),
    "spa_Latn": ("Spanish", "Latin", "Other"),
    "fra_Latn": ("French", "Latin", "Other"),
    "deu_Latn": ("German", "Latin", "Other"),
    "rus_Cyrl": ("Russian", "Cyrillic", "Other"),
    "ukr_Cyrl": ("Ukrainian", "Cyrillic", "Other"),
    "bul_Cyrl": ("Bulgarian", "Cyrillic", "Other"),
    "srp_Cyrl": ("Serbian", "Cyrillic", "Other"),
    "srp_Latn": ("Serbian", "Latin", "Other"),
    "tur_Latn": ("Turkish", "Latin", "Other"),
    "arb_Arab": ("Arabic", "Arabic", "Other"),
    "arb_Latn": ("Arabic", "Latin", "Romanized"),
    "urd_Arab": ("Urdu", "Arabic", "South Asian"),
    "urd_Latn": ("Urdu", "Latin", "Romanized"),
    "hin_Deva": ("Hindi", "Devanagari", "South Asian"),
    "hin_Latn": ("Hindi", "Latin", "Romanized"),
    "mar_Deva": ("Marathi", "Devanagari", "South Asian"),
    "npi_Deva": ("Nepali", "Devanagari", "South Asian"),
    "npi_Latn": ("Nepali", "Latin", "Romanized"),
    "ben_Beng": ("Bengali", "Bengali", "South Asian"),
    "ben_Latn": ("Bengali", "Latin", "Romanized"),
    "sin_Sinh": ("Sinhala", "Sinhala", "South Asian"),
    "sin_Latn": ("Sinhala", "Latin", "Romanized"),
    "tam_Taml": ("Tamil", "Tamil", "South Asian"),
    "zho_Hans": ("Chinese", "Han", "Other"),
    "zho_Hant": ("Chinese", "Han", "Other"),
    "jpn_Jpan": ("Japanese", "Japanese", "Other"),
    "kor_Hang": ("Korean", "Hangul", "Other"),
    "hau_Latn": ("Hausa", "Latin", "Other"),
    "swh_Latn": ("Swahili", "Latin", "Other"),
    "yor_Latn": ("Yoruba", "Latin", "Other"),
}

SCRIPT_PAIRS = [
    ("hin_Latn", "hin_Deva"), ("urd_Latn", "urd_Arab"), ("ben_Latn", "ben_Beng"), ("npi_Latn", "npi_Deva"),
    ("sin_Latn", "sin_Sinh"), ("arb_Latn", "arb_Arab"), ("srp_Latn", "srp_Cyrl"), ("zho_Hant", "zho_Hans"),
]
SWAP_PRONE = ["ben_Beng", "srp_Cyrl", "sin_Sinh", "urd_Arab", "mar_Deva", "tam_Taml"]
FOCUS = ["eng_Latn", "hin_Deva", "hin_Latn", "ben_Beng", "tam_Taml", "sin_Sinh", "srp_Cyrl", "arb_Latn", "hau_Latn", "zho_Hans"]

SCRIPT_RANGES = {
    "Latin": [(0x0041, 0x024F), (0x1E00, 0x1EFF)],
    "Cyrillic": [(0x0400, 0x04FF)],
    "Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "Devanagari": [(0x0900, 0x097F)],
    "Bengali": [(0x0980, 0x09FF)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Sinhala": [(0x0D80, 0x0DFF)],
    "Han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "Japanese": [(0x3040, 0x30FF)],
    "Hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)],
    "Greek": [(0x0370, 0x03FF)],
}

LANGUAGE_NAMES = sorted({v[0] for v in VARIANTS.values()} | {
    "Croatian", "Bosnian", "Macedonian", "Persian", "Punjabi", "Gujarati", "Telugu", "Kannada", "Malayalam",
    "Portuguese", "Italian", "Dutch", "Polish", "Czech", "Indonesian", "Malay", "Vietnamese", "Thai", "Amharic",
    "Somali", "Zulu", "Igbo", "Pashto", "Sanskrit", "Pali", "Romanian", "Greek", "Hebrew", "Latin",
})
