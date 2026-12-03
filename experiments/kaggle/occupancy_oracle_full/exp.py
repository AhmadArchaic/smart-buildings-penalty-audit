"""Occupancy oracle on CtrlX: how much is perfect per-zone occupancy knowledge worth?
Per scenario: pass 1 runs CtrlX and records each zone's true occupancy per step (occupancy does not
depend on the HVAC, checked by comparing the record of every later pass). Later passes know that
record in advance (analysis only, not a legal policy):
  release  - a zone drops to CtrlX's standby band after its last occupied step of the day
  holiday  - every zone stays in standby on days when nobody enters the building
  full_L*  - also: zones nobody uses that day stay in standby all day, and a used zone holds standby
             until L hours before its first occupied step of the day
Prints [variant, scenario, steps, score, comfort, energy, carbon, occupancy_matches_pass1]."""
import os, sys, glob, csv, re
from pathlib import Path
from multiprocessing import Pool
D = os.environ.get("SB_D") or next(str(p.parent) for p in [*Path("/kaggle/input").glob("*/smart_buildings"), *Path("/kaggle/input").glob("*/*/smart_buildings")] if "smart-buildings" in str(p))
POL = os.environ.get("SB_POL") or os.path.dirname(sorted(glob.glob("/kaggle/input/**/policies/ctrl_x.py", recursive=True))[0])
OUT = os.environ.get("SB_OUT", "/kaggle/working/occ_oracle_r2.csv")
STEPS = int(os.environ.get("SB_STEPS", 2016))
VARIANTS = {"release": None, "holiday": "holiday", "full_L1": 1.0}


def keep_mask(occ, day, lead_steps, weekday=None):
    """occ: steps x zones (bool). Returns steps x zones: True = keep CtrlX's band, False = standby."""
    import numpy as np
    keep = np.ones_like(occ, bool)
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        if lead_steps == "holiday":                              # whole building empty all day
            if not occ[idx].any() and weekday is not None and weekday[idx[0]] is not None and weekday[idx[0]] < 5:
                keep[idx] = False
            continue
        for z in range(occ.shape[1]):
            s = idx[occ[idx, z]]
            if len(s) == 0:
                if lead_steps is not None:
                    keep[idx, z] = False                        # nobody comes today
                continue
            keep[idx[idx > s.max()], z] = False                 # after the last departure
            if lead_steps is not None:
                keep[idx[idx < s.min() - lead_steps], z] = False  # before first arrival - lead
    return keep


def run(scen):
    sys.path[:0] = [D, POL]; os.chdir(D)
    import numpy as np
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from ctrl_x import CtrlX
    num = lambda s: int(re.findall(r"\d+", s)[-1])

    def one(policy_cls):
        d = Path("smart_buildings/training_scenarios") / scen
        env = ev.load_hybrid_environment(d / "config.gin")
        tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None; env._occupancy_normalization_constant = 125.0
        rec = []
        orig = env.get_reward_info_and_response
        def hooked():
            ri, rr = orig()
            z = ri.zone_reward_infos
            ts = ri.start_timestamp.seconds                   # called twice per step: keep one record per step
            if not rec or rec[-1][0] != ts:
                rec.append((ts, [z[k].average_occupancy for k in sorted(z, key=num)]))
            return ri, rr
        env.get_reward_info_and_response = hooked
        md = ev.create_building_meta_data(env, d)
        pol = ev.initialize_policy(policy_cls, md, env.action_spec())
        ev.run_policy(env, tr, pol, STEPS)
        r = np.array(tr.rewards, float); c = tr.reward_components or []
        m = lambda k: float(np.mean([x.get(k, 0) for x in c])) if c else None
        assert len(rec) == STEPS, (len(rec), STEPS)
        occ = np.array([o for _, o in rec], float) > 0
        return [float(-r.mean()), m("normalized_productivity_regret"), m("normalized_energy_cost"), m("normalized_carbon_emission")], occ, pol

    class Rec(CtrlX):
        def get_action(self, obs):
            self.hours = getattr(self, "hours", []); self.hours.append(self._hour(obs))
            self.wdays = getattr(self, "wdays", []); self.wdays.append(self._weekday(obs))
            return super().get_action(obs)

    rows = []
    base, occ, pol = one(Rec)
    h = np.array(pol.hours[:STEPS]); day = np.concatenate([[0], np.cumsum(np.diff(h) < 0)])
    wd = pol.wdays[:STEPS]
    rows.append(["ctrlx", scen, STEPS, *base, True])
    print(rows[-1], flush=True)
    for name, lead in VARIANTS.items():
        keep = keep_mask(occ, day, lead if lead in (None, "holiday") else int(round(lead * 12)), wd)
        class Oracle(CtrlX):
            KEEP = keep
            def get_action(self, obs):
                self._oi = getattr(self, "_oi", -1) + 1
                return super().get_action(obs)
            def _band(self, obs, temperature):
                low, high, now = super()._band(obs, temperature)
                i = getattr(self, "_oi", 0)
                if i >= len(self.KEEP):
                    return low, high, now
                k = self.KEEP[i]
                rl, rh = self._standby_band(temperature)
                return np.where(k, low, rl), np.where(k, high, rh), now
        res, occ2, _ = one(Oracle)
        rows.append([name, scen, STEPS, *res, bool(np.array_equal(occ, occ2))])
        print(rows[-1], flush=True)
    return rows


def safe(s):
    try: return run(s)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("FAIL", s, repr(e), flush=True); return [["FAIL", s, "nan", "nan", "nan", "nan", "nan", "nan"]]


if __name__ == "__main__":
    scen = sorted(str(p.relative_to(Path(D) / "smart_buildings/training_scenarios")) for p in (Path(D) / "smart_buildings/training_scenarios").glob("*/*") if (p / "config.gin").exists())
    if os.environ.get("SB_SCEN"): scen = os.environ["SB_SCEN"].split(",")
    print(len(scen), "scenarios; round2:", os.path.exists(os.path.join(D, "smart_buildings", "check_return_air.py")), flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "scenario", "steps", "score", "comfort", "energy", "carbon", "occ_match"])
        with Pool(os.cpu_count()) as pool:
            for rows in pool.imap_unordered(safe, scen):
                for row in rows: w.writerow(row)
                f.flush()
    print("DONE", flush=True)
