import numpy as np
import torch

from .models import DEVICE, fetch


class SAE:
    def __init__(self, params):
        g = lambda *ks: next(params[k] for k in ks if k in params)
        self.W_enc = torch.as_tensor(np.asarray(g("W_enc", "w_enc"))).float().to(DEVICE)
        self.b_enc = torch.as_tensor(np.asarray(g("b_enc"))).float().to(DEVICE)
        self.W_dec = torch.as_tensor(np.asarray(g("W_dec", "w_dec"))).float().to(DEVICE)
        self.b_dec = torch.as_tensor(np.asarray(g("b_dec"))).float().to(DEVICE)
        thr = next((params[k] for k in ("threshold", "log_threshold") if k in params), None)
        self.threshold = None if thr is None else torch.as_tensor(np.asarray(thr)).float().to(DEVICE)
        if "log_threshold" in params:
            self.threshold = self.threshold.exp()
        if self.W_enc.shape[0] != self.W_dec.shape[1]:
            self.W_enc = self.W_enc.T
        self.n = self.W_dec.shape[0]

    def encode(self, x):
        pre = x.to(DEVICE).float() @ self.W_enc + self.b_enc
        if self.threshold is None:
            return torch.relu(pre)
        return pre * (pre > self.threshold)

    def decode(self, a):
        return a @ self.W_dec + self.b_dec


def load_sae(spec, layer):
    s = spec.get("sae")
    if not s:
        return None
    path = s["path"].format(layer=layer)
    try:
        f = fetch(s["repo"], path)
    except Exception:
        try:
            from huggingface_hub import list_repo_files
            files = [x for x in list_repo_files(s["repo"]) if f"/layer_{layer}_" in x and x.startswith("resid_post") and x.endswith(("params.safetensors", "params.npz"))]
            files.sort(key=lambda x: ("resid_post_all/" not in x, "16k" not in x, "l0_small" not in x, "affine" in x, len(x)))
            if not files:
                print(f"no SAE found for layer {layer} in {s['repo']}")
                return None
            f = fetch(s["repo"], files[0])
        except Exception as e:
            print(f"SAE unavailable for layer {layer}: {e}")
            return None
    if f.endswith(".npz"):
        params = dict(np.load(f))
    else:
        from safetensors.numpy import load_file
        params = load_file(f)
    return SAE(params)
