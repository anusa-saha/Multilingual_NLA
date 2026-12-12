import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _t(x, dtype=torch.float32):
    return x.to(DEV, dtype) if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), device=DEV, dtype=dtype)


def probe(Xtr, ytr, Xte, yte, n_classes=None, wd=1e-4, iters=200):
    """Multinomial logistic regression (standardised inputs, L-BFGS). Returns accuracy, predictions and confusion matrix."""
    Xtr, Xte = _t(Xtr), _t(Xte)
    ytr, yte = _t(ytr, torch.long), _t(yte, torch.long)
    k = n_classes or int(max(ytr.max(), yte.max())) + 1
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], k, device=DEV, requires_grad=True)
    b = torch.zeros(k, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        pred = (Xte @ W + b).argmax(1)
    conf = np.zeros((k, k), dtype=np.int64)
    np.add.at(conf, (yte.cpu().numpy(), pred.cpu().numpy()), 1)
    return {"acc": float((pred == yte).float().mean()), "pred": pred.cpu().numpy(), "confusion": conf}


def probe_tuned(Xtr, ytr, Xte, yte, groups, grid=(1e-5, 1e-4, 1e-3, 1e-2), iters=200, seed=0):
    """Logistic probe with the L2 strength picked on held-out groups (passages) of the training set, then refit on all of it."""
    groups = np.asarray(groups)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    val_g = rng.choice(ug, size=max(1, len(ug) // 5), replace=False)
    val = np.isin(groups, val_g)
    k = int(max(np.max(ytr), np.max(yte))) + 1
    scores = {wd: probe(Xtr[~val], ytr[~val], Xtr[val], ytr[val], k, wd=wd, iters=iters)["acc"] for wd in grid}
    best = max(scores, key=scores.get)
    out = probe(Xtr, ytr, Xte, yte, k, wd=best, iters=iters)
    out["wd"], out["val_scores"] = best, scores
    return out


def lda(X, y, k=None, shrink=0.1):
    """Orthonormal basis (d x k) of the Fisher discriminant subspace for labels y."""
    X, y = _t(X, torch.float64), _t(y, torch.long)
    classes = torch.unique(y)
    k = k or len(classes) - 1
    mu = X.mean(0)
    Sw = torch.zeros(X.shape[1], X.shape[1], device=DEV, dtype=torch.float64)
    Sb = torch.zeros_like(Sw)
    for c in classes:
        Xc = X[y == c]
        mc = Xc.mean(0)
        Xc = Xc - mc
        Sw += Xc.T @ Xc
        Sb += len(Xc) * torch.outer(mc - mu, mc - mu)
    Sw /= len(X)
    Sb /= len(X)
    Sw = (1 - shrink) * Sw + shrink * torch.trace(Sw) / Sw.shape[0] * torch.eye(Sw.shape[0], device=DEV, dtype=torch.float64)
    ev, U = torch.linalg.eigh(Sw)
    Wi = U @ torch.diag(ev.clamp_min(1e-10).rsqrt()) @ U.T
    ev2, V = torch.linalg.eigh(Wi @ Sb @ Wi)
    dirs = Wi @ V[:, -k:]
    Q, _ = torch.linalg.qr(dirs)
    return Q.float().cpu()


def random_basis(d, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return Q.float()


def project(X, Q):
    Q = Q.to(X.device, X.dtype)
    return X @ Q @ Q.T


def leace_fit(X, y, ridge=1e-4):
    """LEACE eraser (Belrose et al. 2023) for categorical labels; returns a function x -> erased x."""
    X = _t(X, torch.float64)
    Z = torch.nn.functional.one_hot(_t(y, torch.long)).to(torch.float64)
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    S = Xc.T @ Xc / len(X)
    S += ridge * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], device=DEV, dtype=torch.float64)
    ev, U = torch.linalg.eigh(S)
    W = U @ torch.diag(ev.clamp_min(1e-12).rsqrt()) @ U.T
    Wp = U @ torch.diag(ev.clamp_min(1e-12).sqrt()) @ U.T
    Sxz = Xc.T @ Zc / len(X)
    u, s, _ = torch.linalg.svd(W @ Sxz, full_matrices=False)
    u = u[:, s > s.max() * 1e-6]
    P = u @ u.T
    M = (Wp @ P @ W).float()
    mu = mu.float()

    def erase(x):
        x = x.to(DEV, torch.float32)
        return (x - (x - mu) @ M.T).cpu()
    erase.rank = u.shape[1]
    return erase


def variance_decomposition(M):
    """M: [variants, passages, d] passage-mean vectors. Shares of variance for language, passage and interaction."""
    M = _t(M, torch.float64)
    g = M.mean((0, 1))
    total = ((M - g) ** 2).sum(-1).mean()
    lang = ((M.mean(1) - g) ** 2).sum(-1).mean()
    pas = ((M.mean(0) - g) ** 2).sum(-1).mean()
    return {"language": float(lang / total), "passage": float(pas / total), "interaction": float(1 - (lang + pas) / total)}


def linear_cka(X, Y):
    X, Y = _t(X, torch.float64), _t(Y, torch.float64)
    X, Y = X - X.mean(0), Y - Y.mean(0)
    hsic = (X.T @ Y).norm() ** 2
    return float(hsic / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def ridge_map(X, Y, lam=1.0):
    """Affine map X -> Y shrunk toward identity: a linear tuned lens."""
    X, Y = _t(X, torch.float64), _t(Y, torch.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    d = X.shape[1]
    scale = (Xc ** 2).sum() / d
    I = torch.eye(d, device=DEV, dtype=torch.float64)
    W = torch.linalg.solve(Xc.T @ Xc + lam * scale * I, Xc.T @ Yc + lam * scale * I)
    return W.float().cpu(), mx.float().cpu(), my.float().cpu()


def subspace_overlap(U, V):
    """Mean squared cosine between orthonormal bases U (d x a) and V (d x b), normalised by min(a, b)."""
    return float((U.T.double() @ V.double()).pow(2).sum() / min(U.shape[1], V.shape[1]))


def cluster_ci(values, clusters, B=1000, seed=0):
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    ok = ~np.isnan(values)
    values, clusters = values[ok], clusters[ok]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    uniq = np.unique(clusters)
    sums = np.array([values[clusters == c].sum() for c in uniq])
    cnts = np.array([(clusters == c).sum() for c in uniq])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (B, len(uniq)))
    boots = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return values.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)
