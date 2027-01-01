"""How much of the loop-only dependence do the tests miss? (Section 4.3)

Run from the repository root, after the loop probe results exist:
    python experiments/loop_information.py
For every tanh and sine setting of the probe at 10,000 rows, computes the
dependence itself, its bound from the loop gain, and the approximate power of a
likelihood-ratio test that knows the model, next to what RCoT and Fisher-z
detected. Also compares loops with equal gain, and checks the power
approximation by simulation in four settings. Writes results/loop_information.json.
"""
import glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from sigmasim.loop_information import approx_power, dependence, gain_bound, lr_power

N = 10000
probe = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "results" / "loops_part*.jsonl"))) for l in open(f)]
settings = []
for r in probe:
    if r["n"] != N or r["kind"] == "linear":
        continue
    w = [r["weight"]] * r["length"]
    if r["weak"] is not None:
        w[-1] = r["weak"]
    info, gain = dependence(w, r["kind"]), float(np.prod(w))
    settings.append({"kind": r["kind"], "length": r["length"], "weight": r["weight"], "weak": r["weak"],
                     "gain": round(gain, 4), "information": info, "bound": gain_bound(gain),
                     "ideal_power": round(approx_power(info, N), 4),
                     "rcot": r["rcot_detected"] / r["reps"], "fisherz": r["fisherz_detected"] / r["reps"]})
missed = [s for s in settings if s["ideal_power"] >= 0.8 and s["rcot"] <= 0.1]
equal_gain = []
for kind in ("sin", "tanh"):
    for w in ([0.5 ** (1 / 2)] * 2, [0.95, 0.5 / 0.95], [0.5 ** (1 / 3)] * 3, [0.95, 0.95, 0.5 / 0.95 ** 2],
              [0.5 ** (1 / 4)] * 4, [0.5 ** (1 / 5)] * 5):
        equal_gain.append({"kind": kind, "weights": [round(v, 3) for v in w], "information": dependence(w, kind)})
checks = []
for w, kind in (([0.9] * 4, "sin"), ([0.9] * 5, "sin"), ([0.9, 0.1], "sin"), ([0.7] * 5, "tanh")):
    checks.append({"kind": kind, "weights": w, "approx_power": round(approx_power(dependence(w, kind), N), 3),
                   "simulated_power": lr_power(w, kind)})
out = {"rows": N, "settings": len(settings), "within_bound": sum(s["information"] <= s["bound"] for s in settings),
       "ideal_80_rcot_10": len(missed), "max_rcot_in_those": max(s["rcot"] for s in missed),
       "ideal_below_half": sum(s["ideal_power"] < 0.5 for s in settings),
       "equal_gain": equal_gain, "power_checks": checks, "by_setting": settings}
(ROOT / "results" / "loop_information.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "by_setting"}, indent=1))
