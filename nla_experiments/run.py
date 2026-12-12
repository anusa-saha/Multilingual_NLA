import argparse
import shutil

from . import config as C
from . import experiments  # noqa: F401
from .pipeline import REGISTRY, Run


def closure(ids):
    out, stack = [], list(ids)
    while stack:
        e = stack.pop()
        if e in out:
            continue
        out.append(e)
        stack.extend(REGISTRY[e].after)
    return [e for e in REGISTRY if e in out]


def main():
    ap = argparse.ArgumentParser(description="Run the multilingual NLA experiments for one model.")
    ap.add_argument("--model", choices=list(C.MODELS))
    ap.add_argument("--only", default="", help="comma-separated experiment ids (their prerequisites are added)")
    ap.add_argument("--skip", default="", help="comma-separated experiment ids to leave out")
    ap.add_argument("--redo", default="", help="experiment ids whose steps are run again (jobs kept)")
    ap.add_argument("--redo-jobs", default="", help="experiment ids whose generated explanations are deleted and redone")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for e in REGISTRY.values():
            print(f"{e.id}  {e.title}  [after: {', '.join(e.after) or '-'}]{'  (' + ', '.join(e.models) + ' only)' if e.models else ''}")
        return
    if not a.model:
        ap.error("--model is required")
    run = Run(a.model)
    for e in list(filter(None, a.redo.split(","))) + list(filter(None, a.redo_jobs.split(","))):
        for f in run.state.glob(f"{e}.*.done"):
            f.unlink()
    for e in filter(None, a.redo_jobs.split(",")):
        shutil.rmtree(run.jobs / e, ignore_errors=True)
    ids = [e for e in a.only.split(",") if e] or list(REGISTRY)
    active = [e for e in closure(ids) if e not in set(filter(None, a.skip.split(",")))]
    run.log(f"experiments: {', '.join(active)}")
    run.execute(active)


if __name__ == "__main__":
    main()
