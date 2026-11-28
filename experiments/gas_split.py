"""Where does occupied-hour reheat gas go? Usage: gas_split.py MODULE:CLASS BUILDING WEATHER STEPS"""
import sys, importlib
sys.path[:0] = ['/home/claude/sb2', '/home/claude/work']
from pathlib import Path
import numpy as np
from smart_buildings import evaluate as ev
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
from smart_buildings.smart_control.simulator import vav as vavmod, constants as C

log = []
orig = vavmod.Vav.compute_reheat_energy_rate
def patched(self, ts, tw):
    q = orig(self, ts, tw)
    log.append((id(self), self.flow_rate_demand, ts, q, self.damper_setting))
    return q
vavmod.Vav.compute_reheat_energy_rate = patched

spec, b, w, steps = sys.argv[1:5]
mod, cls = spec.split(':'); P = getattr(importlib.import_module(mod), cls)
d = Path(f'smart_buildings/training_scenarios/{b}/{w}')
env = ev.load_hybrid_environment(d / 'config.gin')
tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path = None; env._occupancy_normalization_constant = 125.0
md = ev.create_building_meta_data(env, d)
pol = ev.initialize_policy(P, md, env.action_spec())
names = list(md['observation_field_names']); io = names.index('num_occupants')
vavs = env.building.simulator.hvac.vavs
vid = {id(v): k for k, v in vavs.items()}
tr.reset(); obs = tr.last_obs
cp = C.AIR_DENSITY * C.AIR_HEAT_CAPACITY
agg = dict(steps=0, reheat=0., cold=0., floor_reheat=0., nonneed_reheat=0., minflow=0., flow=0.)
for _ in range(int(steps)):
    occ = float(obs[io]) > 0.5
    del log[:]
    obs, *_ = tr.step(pol.get_action(obs))
    if not occ: continue
    agg['steps'] += 1
    for oid, flow, ts, q, damper in log:
        v = vavs[vid[oid]]; tz = v.zone_air_temperature
        lo = v.zone_air_heating_temperature_setpoint if hasattr(v, 'zone_air_heating_temperature_setpoint') else 293.0
        cold = flow * cp * max(tz - ts, 0.0)          # heat spent only to bring supply air up to zone temp
        agg['reheat'] += q; agg['cold'] += min(cold, q); agg['flow'] += flow
        at_floor = damper <= 0.101
        if at_floor: agg['floor_reheat'] += q; agg['minflow'] += flow
        if tz > lo + 0.5: agg['nonneed_reheat'] += q   # zone comfortably above its heating setpoint
R = agg['reheat'] or 1e-9
print(f"occupied steps {agg['steps']}")
print(f"reheat spent lifting cold supply air to zone temp: {agg['cold']/R*100:.1f}%")
print(f"reheat in boxes at the 10% damper floor:          {agg['floor_reheat']/R*100:.1f}%  (their airflow share {agg['minflow']/max(agg['flow'],1e-9)*100:.1f}%)")
print(f"reheat in zones >0.5 K above heating setpoint:     {agg['nonneed_reheat']/R*100:.1f}%")
