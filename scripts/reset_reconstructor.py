import argparse
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nla_mling.experiments  # noqa: F401
from nla_mling.pipeline import REGISTRY

USES = ("ctx.results", "baseline(", "fve", "reconstruct", "mse", 'load("recon')
KEEP = {"E41.compare", "E41.analyze"}


def affected():
    out = []
    for e in REGISTRY.values():
        hit = False
        for s in e.steps:
            src = inspect.getsource(s.fn)
            if s.id in KEEP:
                continue
            if s.kind == "cpu":
                uses = any(k in src for k in USES)
            elif s.kind == "ar":
                uses = True
            else:
                uses = any(k in src for k in ("fve", "reconstruct", 'load("recon'))
            hit = hit or uses
            if hit:
                out.append(s.id)
    return out


ap = argparse.ArgumentParser(description="Forget every result that depends on the reconstructor, keeping activations and explanations")
ap.add_argument("--model", required=True)
ap.add_argument("--out", default="outputs")
ap.add_argument("--apply", action="store_true", help="delete; without it, only list what would go")
a = ap.parse_args()
root = Path(a.out) / a.model
steps = affected()
markers = [root / "state" / f"{s}.done" for s in steps]
markers = [m for m in markers if m.exists()]
scored = sorted(root.glob("jobs/*/*.scored.parquet")) + sorted(root.glob("jobs/*/*.recon.pt"))
print(f"steps to redo ({len(steps)}): {', '.join(steps)}")
print(f"done markers to delete: {len(markers)}")
print(f"scored job files to delete: {len(scored)} (explanations are kept; only the reconstructor scoring reruns)")
if a.apply:
    for p in markers + scored:
        p.unlink()
    print("deleted")
else:
    print("dry run: add --apply to delete")
