"""Warm start: is carrying a learned building model from one scenario to the next worth anything?
CtrlX keeps Wu's floor-plan prior fixed (only a residual EMA adapts); its optional online identification
(per-zone RLS, ident_enabled) learns a model, but from scratch in every scenario. Per building, the five
weathers run in a fixed order:
  ctrlx       - CtrlX as shipped (identification off)
  ident_cold  - identification on, every scenario starts from the prior
  ident_warm  - identification on, each scenario starts from the model learned on the previous weather
Prints [variant, scenario, position_in_chain, score, comfort, energy, carbon]."""
import os, sys, glob, csv
from pathlib import Path
from multiprocessing import Pool
D = os.environ.get("SB_D") or next(str(p.parent) for p in [*Path("/kaggle/input").glob("*/smart_buildings"), *Path("/kaggle/input").glob("*/*/smart_buildings")] if "smart-buildings" in str(p))
POL = os.environ.get("SB_POL") or os.path.dirname(sorted(glob.glob("/kaggle/input/**/policies/ctrl_x.py", recursive=True))[0])
OUT = os.environ.get("SB_OUT", "/kaggle/working/warm_start_r2.csv")
STEPS = int(os.environ.get("SB_STEPS", 2016))
ORDER = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]
STATE = ("_id_w", "_id_P", "_id_updates", "_id_residual", "residual", "model_error")


def run_one(scen, carry=None, ident=True):
    sys.path[:0] = [D, POL]; os.chdir(D)
    import numpy as np
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from ctrl_x import CtrlX

    class Warm(CtrlX):
        PARAMS = {**CtrlX.PARAMS, "ident_enabled": bool(ident)}
        def reset(self):
            super().reset()
            if carry is not None:
                for k in STATE:
                    setattr(self, k, np.array(carry[k], copy=True) if carry[k] is not None else None)
                if getattr(self, "_id_w", None) is not None:      # per-step buffers restart with the scenario
                    self._id_prev_q = np.zeros(self.n_zones); self._id_prev_delta = np.zeros(self.n_zones)

    d = Path("smart_buildings/training_scenarios") / scen
    env = ev.load_hybrid_environment(d / "config.gin")
    tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None; env._occupancy_normalization_constant = 125.0
    md = ev.create_building_meta_data(env, d)
    pol = ev.initialize_policy(Warm, md, env.action_spec())
    ev.run_policy(env, tr, pol, STEPS)
    r = np.array(tr.rewards, float); c = tr.reward_components or []
    m = lambda k: float(np.mean([x.get(k, 0) for x in c])) if c else None
    res = [float(-r.mean()), m("normalized_productivity_regret"), m("normalized_energy_cost"), m("normalized_carbon_emission")]
    g = lambda k: getattr(pol, k, None)
    return res, {k: (None if g(k) is None else np.array(g(k), copy=True)) for k in STATE}


def job(task):
    kind, payload = task
    try:
        if kind in ("ctrlx", "ident_cold"):
            scen, pos = payload
            res, _ = run_one(scen, ident=(kind == "ident_cold"))
            rows = [[kind, scen, pos, *res]]
        else:                                                   # one warm chain over a building's weathers
            rows, carry = [], None
            for pos, scen in enumerate(payload):
                res, carry = run_one(scen, carry)
                rows.append(["ident_cold" if pos == 0 else "ident_warm", scen, pos, *res])
        for row in rows: print(row, flush=True)
        return rows
    except Exception as e:
        import traceback; traceback.print_exc()
        print("FAIL", task, repr(e), flush=True); return [["FAIL", str(payload), -1, "nan", "nan", "nan", "nan"]]


if __name__ == "__main__":
    root = Path(D) / "smart_buildings/training_scenarios"
    chains = []
    for b in sorted(p.name for p in root.iterdir() if p.is_dir()):
        ws = {p.name.split("_")[0]: f"{b}/{p.name}" for p in (root / b).iterdir() if (p / "config.gin").exists()}
        chains.append([ws[w] for w in ORDER if w in ws])
    if os.environ.get("SB_BUILDINGS"):
        keep = os.environ["SB_BUILDINGS"].split(","); chains = [c for c in chains if c[0].split("/")[0] in keep]
    tasks = [("chain", c) for c in chains] + [("ident_cold", (s, i)) for c in chains for i, s in enumerate(c) if i > 0] \
        + [("ctrlx", (s, i)) for c in chains for i, s in enumerate(c)]
    print(len(chains), "buildings,", sum(len(c) for c in chains) * 3 - len(chains), "runs; round2:", os.path.exists(os.path.join(D, "smart_buildings", "check_return_air.py")), flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "scenario", "position", "score", "comfort", "energy", "carbon"])
        with Pool(os.cpu_count()) as pool:
            for rows in pool.imap_unordered(job, tasks):
                for row in rows: w.writerow(row)
                f.flush()
    print("DONE", flush=True)
