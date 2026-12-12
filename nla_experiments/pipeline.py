import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import plots
from .data import Corpus
from .evaluate import Evaluator
from .models import Models, load_meta, mse

REGISTRY = {}
KIND_ORDER = ["base", "base_eager", "av", "ar", "tracer", "cpu"]


class Experiment:
    def __init__(self, eid, title, after=(), models=None):
        self.id, self.title, self.after, self.models = eid, title, list(after), models
        self.steps = []
        REGISTRY[eid] = self

    def step(self, kind, wait_jobs=False):
        def deco(fn):
            self.steps.append(Step(self, fn.__name__, kind, fn, wait_jobs))
            return fn
        return deco


class Step:
    def __init__(self, exp, name, kind, fn, wait_jobs):
        self.exp, self.name, self.kind, self.fn, self.wait_jobs = exp, name, kind, fn, wait_jobs

    @property
    def id(self):
        return f"{self.exp.id}.{self.name}"


PROCESSORS = {}


def processor(name):
    def deco(factory):
        PROCESSORS[name] = factory
        return factory
    return deco


class Run:
    def __init__(self, model):
        self.model = model
        self.spec = C.MODELS[model]
        self.meta = load_meta(self.spec["av"])
        self.L = int(self.meta["extraction_layer_index"])
        self.d = int(self.meta["d_model"])
        self.out = C.OUT / model
        self.state = self.out / "state"
        self.jobs = self.out / "jobs"
        for p in (self.state, self.jobs, self.out / "logs"):
            p.mkdir(parents=True, exist_ok=True)
        self.corpus = Corpus(model)
        self.models = Models(self.spec, self.L)
        self._evaluator = None
        self.failed = set()

    @property
    def evaluator(self):
        if self._evaluator is None:
            self._evaluator = Evaluator(self.corpus)
        return self._evaluator

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {self.model}: {msg}"
        print(line, flush=True)
        with open(self.out / "logs" / "run.log", "a") as f:
            f.write(line + "\n")

    def done(self, step):
        return (self.state / f"{step.id}.done").exists()

    def job_paths(self, eid):
        d = self.jobs / eid
        return sorted(d.glob("*.job.pt")) if d.exists() else []

    def job_status(self, path):
        stem = path.name[:-len(".job.pt")]
        d = path.parent
        if (d / f"{stem}.failed").exists():
            return "failed"
        if (d / f"{stem}.scored.parquet").exists():
            return "scored"
        if (d / f"{stem}.expl.parquet").exists():
            return "explained"
        return "new"

    def jobs_finished(self, eid):
        return all(self.job_status(p) in ("scored", "failed") for p in self.job_paths(eid))

    def exp_finished(self, eid):
        e = REGISTRY[eid]
        return all(self.done(s) for s in e.steps) and self.jobs_finished(eid)

    def ready(self, step, active):
        e = step.exp
        if step.id in self.failed or any(f.startswith(e.id + ".") for f in self.failed):
            return False
        for a in e.after:
            if a in active and not self.exp_finished(a):
                return False
            if a in active and any(f.startswith(a + ".") for f in self.failed):
                return False
        i = e.steps.index(step)
        if any(not self.done(s) for s in e.steps[:i]):
            return False
        if step.wait_jobs and not self.jobs_finished(e.id):
            return False
        return True

    def run_step(self, step, model):
        ctx = Ctx(self, step.exp)
        t = time.time()
        self.log(f"start {step.id} [{step.kind}]")
        try:
            step.fn(ctx, model)
            (self.state / f"{step.id}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            self.log(f"done  {step.id} in {time.time() - t:.0f}s")
        except Exception:
            self.failed.add(step.id)
            tb = traceback.format_exc()
            self.log(f"FAILED {step.id}\n{tb}")
            with open(self.out / "logs" / "errors.log", "a") as f:
                f.write(f"==== {step.id}\n{tb}\n")
            from .models import free
            free()

    def pending_jobs(self, status, active):
        return [p for eid in active for p in self.job_paths(eid) if self.job_status(p) == status]

    def execute(self, active):
        active = [e for e in active if REGISTRY[e].models is None or self.model in REGISTRY[e].models]
        steps = [s for e in active for s in REGISTRY[e].steps]
        while True:
            todo = [s for s in steps if not self.done(s) and s.id not in self.failed and not any(s.id.startswith(f.split(".")[0] + ".") for f in self.failed)]
            ready = [s for s in todo if self.ready(s, active)]
            work = {k: [s for s in ready if s.kind == k] for k in KIND_ORDER}
            if self.pending_jobs("new", active):
                work["av"] = work["av"] + ["jobs"]
            if self.pending_jobs("explained", active):
                work["ar"] = work["ar"] + ["jobs"]
            kinds = [k for k in KIND_ORDER if work[k]]
            if not kinds:
                left = [s.id for s in todo]
                if left:
                    self.log(f"stopped: {len(left)} steps blocked by failures: {left}")
                break
            kind = self.models.cur if self.models.cur in kinds else ("cpu" if "cpu" in kinds else kinds[0])
            self.session(kind, steps, active)
        self.models.release()
        bad_jobs = [f"{p.parent.name}/{p.name[:-len('.job.pt')]}" for e in active for p in self.job_paths(e) if self.job_status(p) == "failed"]
        self.log(f"finished; failed steps: {sorted(self.failed) or 'none'}; failed generation jobs: {bad_jobs or 'none'}")

    def session(self, kind, steps, active):
        try:
            model = None if kind == "cpu" else self.models.get(kind)
        except Exception:
            tb = traceback.format_exc()
            blocked = [s for s in steps if s.kind == kind and not self.done(s) and self.ready(s, active)]
            self.log(f"could not load the {kind} model; steps {[s.id for s in blocked]} fail\n{tb}")
            with open(self.out / "logs" / "errors.log", "a") as f:
                for s in blocked:
                    f.write(f"==== {s.id}\n{tb}\n")
            self.failed.update(s.id for s in blocked)
            self.models.release()
            return
        progressed = True
        while progressed:
            progressed = False
            for s in steps:
                if s.kind == kind and not self.done(s) and s.id not in self.failed and self.ready(s, active):
                    self.run_step(s, model)
                    progressed = True
            if kind == "av":
                new = self.pending_jobs("new", active)
                if new:
                    self.explain_jobs(model, new)
                    progressed = True
            if kind == "ar":
                ex = self.pending_jobs("explained", active)
                if ex:
                    self.score_jobs(model, ex)
                    progressed = True

    def explain_jobs(self, av, paths):
        plain, special = [], []
        for p in paths:
            job = torch.load(p, weights_only=False)
            (plain if not job["opts"] else special).append((p, job))
        self.log(f"explaining {sum(len(j['vectors']) for _, j in plain)} rows in {len(plain)} plain jobs, {len(special)} special jobs")
        if plain:
            groups, cur, n = [], [], 0
            for pj in plain:
                cur.append(pj)
                n += len(pj[1]["vectors"])
                if n >= 20 * av.bs:
                    groups.append(cur)
                    cur, n = [], 0
            if cur:
                groups.append(cur)
            for g in groups:
                t = time.time()
                vec = torch.cat([j["vectors"].float() for _, j in g])
                try:
                    raws = av.explain(vec)
                except Exception:
                    self._fail_jobs([p for p, _ in g], traceback.format_exc())
                    continue
                k = 0
                for p, j in g:
                    self._write_expl(p, raws[k:k + len(j["vectors"])])
                    k += len(j["vectors"])
                self.log(f"  {len(vec)} rows in {time.time() - t:.0f}s")
        for p, j in special:
            t = time.time()
            try:
                opts = dict(j["opts"])
                if "processor" in opts:
                    name, payload = opts.pop("processor")
                    opts["processor"] = PROCESSORS[name](av, payload)
                rows = pd.read_parquet(_rows_path(p))
                keys = list(zip(rows.variant, rows.passage_id)) if "variant" in rows else None
                raws = av.explain(j["vectors"].float(), keys=keys, **opts)
                self._write_expl(p, raws)
                self.log(f"  {p.parent.name}/{p.name[:-7]}: {len(raws)} rows in {time.time() - t:.0f}s")
            except Exception:
                self._fail_jobs([p], traceback.format_exc())

    def _fail_jobs(self, paths, tb):
        for p in paths:
            Path(str(p)[:-len(".job.pt")] + ".failed").write_text(tb)
        self.log(f"job failure ({len(paths)} jobs):\n{tb}")
        from .models import free
        free()

    def _write_expl(self, path, raws):
        from .models import Verbalizer
        parsed = [Verbalizer.parse(r) for r in raws]
        pd.DataFrame({"raw": raws, "explanation": [p[0] for p in parsed], "complete": [p[1] for p in parsed]}).to_parquet(
            str(path)[:-len(".job.pt")] + ".expl.parquet")

    def score_jobs(self, ar, paths):
        self.log(f"scoring {len(paths)} jobs")
        for p in paths:
            try:
                stem = str(p)[:-len(".job.pt")]
                job = torch.load(p, weights_only=False)
                rows = pd.read_parquet(_rows_path(p))
                ex = pd.read_parquet(stem + ".expl.parquet")
                rows = rows.rename(columns={"mse": "mse_orig", "cosine": "cos_orig"})
                rows = rows.drop(columns=[c for c in list(ex.columns) + ["fve", "cos"] if c in rows])
                rec = ar.reconstruct(ex.explanation.fillna("").tolist())
                gold = job.get("gold")
                gold = job["vectors"] if gold is None else gold
                m = mse(rec, gold.float(), ar.scale).numpy()
                cos = torch.nn.functional.cosine_similarity(rec, gold.float(), dim=-1).numpy()
                df = pd.concat([rows.reset_index(drop=True), ex.reset_index(drop=True)], axis=1)
                df["mse"], df["cos"] = m, cos
                df["fve"] = 1 - m / self.spec["denom"]
                df = self.evaluator.score(df)
                torch.save(rec.bfloat16(), stem + ".recon.pt")
                df.to_parquet(stem + ".scored.parquet")
            except Exception:
                self._fail_jobs([p], traceback.format_exc())


def _rows_path(job_path):
    return str(job_path)[:-len(".job.pt")] + ".rows.parquet"


def _with(p, suffix):
    """p plus a file ending; unlike Path.with_suffix it keeps names such as subword_1.25 whole."""
    p = Path(p)
    return p.with_name(p.name + suffix)


class Ctx:
    def __init__(self, run, exp):
        self.run, self.exp = run, exp
        self.model, self.spec, self.L, self.d = run.model, run.spec, run.L, run.d
        self.corpus = run.corpus
        self.dir = run.out / f"{exp.id}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.plots = plots
        self.rng = np.random.default_rng(C.SEED)

    @property
    def evaluator(self):
        return self.run.evaluator

    def log(self, msg):
        self.run.log(f"{self.exp.id}: {msg}")

    def path(self, name):
        return self.dir / name

    def fig(self, name):
        return self.dir / "plots" / name

    def save(self, name, obj):
        p = self.dir / "data" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, pd.DataFrame):
            obj.to_parquet(_with(p, ".parquet"))
        elif isinstance(obj, (dict, list)) and name.endswith(".json"):
            p.write_text(json.dumps(obj, indent=1, default=_json_default))
        else:
            torch.save(obj, _with(p, ".pt"))

    def load(self, name, exp=None):
        d = (self.run.out / exp if exp else self.dir) / "data"
        p = d / name
        if name.endswith(".json"):
            return json.loads(p.read_text())
        if _with(p, ".parquet").exists():
            return pd.read_parquet(_with(p, ".parquet"))
        return torch.load(_with(p, ".pt"), weights_only=False)

    def has(self, name, exp=None):
        d = (self.run.out / exp if exp else self.dir) / "data"
        return any(_with(d / name, s).exists() for s in (".parquet", ".pt", ".json")) or (d / name).exists()

    def table(self, df, name):
        p = self.dir / "tables" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(_with(p, ".csv"), index=False)
        return df

    def add_job(self, cond, rows, vectors, gold=None, **opts):
        d = self.run.jobs / self.exp.id
        d.mkdir(parents=True, exist_ok=True)
        stem = d / cond
        if Path(f"{stem}.expl.parquet").exists():
            return
        assert len(rows) == len(vectors), (cond, len(rows), len(vectors))
        rows = rows.reset_index(drop=True).copy()
        rows["cond"] = cond
        rows.to_parquet(f"{stem}.rows.parquet")
        torch.save({"vectors": vectors.detach().cpu().bfloat16(), "gold": None if gold is None else gold.detach().cpu().bfloat16(),
                    "opts": {k: v for k, v in opts.items() if v is not None}}, f"{stem}.job.pt")

    def results(self, cond=None, exp=None):
        d = self.run.jobs / (exp or self.exp.id)
        files = [d / f"{cond}.scored.parquet"] if cond else sorted(d.glob("*.scored.parquet"))
        files = [f for f in files if f.exists()]
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    def recon(self, cond, exp=None):
        return torch.load(self.run.jobs / (exp or self.exp.id) / f"{cond}.recon.pt").float()

    def job_vectors(self, cond, exp=None):
        j = torch.load(self.run.jobs / (exp or self.exp.id) / f"{cond}.job.pt", weights_only=False)
        return j["vectors"].float(), (j["gold"].float() if j["gold"] is not None else j["vectors"].float())

    def shared(self, name):
        return self.load(name, exp="S00")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
