import subprocess, time, datetime as dt
import pandas as pd
from meters import NvmlCounter, CodeCarbonMeter, measure
from runner import load_model, load_prompts, run_all

prompts = load_prompts()[:16]
model = load_model("fp16")
for _ in range(2):
    run_all(model, prompts, 8, 500)  # warm-up

Q = "timestamp,power.draw,clocks.sm,clocks.mem,pstate,clocks_throttle_reasons.active"
smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits",
                        "-l", "1", "-f", "results/diag_smi.csv"])
conds = {
    "alone": lambda: [NvmlCounter()],
    "cc_1s": lambda: [CodeCarbonMeter(), NvmlCounter()],
    "cc_15s": lambda: [CodeCarbonMeter(measure_power_secs=15), NvmlCounter()],
}
phases = []
try:
    time.sleep(3)
    for _ in range(3):
        for label, make in conds.items():
            time.sleep(20)
            meters = make()
            run_all(model, prompts[:8], 8, 50)
            t0 = dt.datetime.now()
            res = measure(meters, lambda: run_all(model, prompts, 8, 500))
            t1 = dt.datetime.now()
            c = res["nvml_counter"]
            phases.append((label, t0, t1, c["joules"] / c["work_seconds"]))
finally:
    smi.terminate()

d = pd.read_csv("results/diag_smi.csv", header=None, skipinitialspace=True,
                names=["ts", "power", "sm", "mem", "pstate", "throttle"])
d["ts"] = pd.to_datetime(d.ts.str.strip(), format="%Y/%m/%d %H:%M:%S.%f")
print(f"\n{'phase':8} {'counter W':>10} {'smi W':>7} {'sm MHz':>7} {'mem MHz':>8} {'pstate':>7} throttle")
for label, t0, t1, w in phases:
    x = d[(d.ts >= t0) & (d.ts <= t1)]
    print(f"{label:8} {w:10.1f} {x.power.mean():7.1f} {x.sm.mean():7.0f} {x.mem.mean():8.0f} "
          f"{x.pstate.mode().iat[0]:>7} {x.throttle.mode().iat[0]}")