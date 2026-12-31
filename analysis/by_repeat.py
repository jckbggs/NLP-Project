import glob
import json

import pandas as pd

files = sorted(f for f in glob.glob("results/raw/repeat_*.csv") if "quick" not in f)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
cfg = ["precision", "batch_size", "n_new"]
key = ["repeat", "order"]

inner = df[df.meter == "nvml_counter"][key + ["joules"]].rename(columns={"joules": "inner_j"})
d = df.merge(inner, on=key)
d["pct_vs_inner"] = 100 * (d.joules - d.inner_j) / d.inner_j
sampler = (d[d.meter.str.startswith("nvml_sampled")]
           .groupby("repeat").pct_vs_inner.mean().rename("sampler_bias_pct"))

alone = (df[(df.meter == "nvml_counter") & (df.arrangement == "counter")]
         [["repeat"] + cfg + ["joules"]].rename(columns={"joules": "alone_j"}))
ov = (df[(df.meter == "nvml_counter") & (df.arrangement != "counter")]
      .merge(alone, on=["repeat"] + cfg))
ov["overhead_pct"] = 100 * (ov.joules - ov.alone_j) / ov.alone_j
cc = (ov[ov.arrangement == "counter+codecarbon"]
      .groupby("repeat").overhead_pct.mean().rename("codecarbon_overhead_pct"))
zeus = (ov[ov.arrangement == "counter+zeus"]
        .groupby("repeat").overhead_pct.mean().rename("zeus_overhead_pct"))

a = df[(df.meter == "nvml_counter") & (df.arrangement == "counter")].copy()
a["work_ratio"] = a.work_seconds / a.groupby(cfg).work_seconds.transform("median")
a["energy_ratio"] = a.joules / a.groupby(cfg).joules.transform("median")
speed = a.groupby("repeat")[["work_ratio", "energy_ratio", "clock_end", "temp_start"]].mean()

rows = []
for f in files:
    m = json.load(open(f.replace(".csv", "_meta.json")))
    rows.append({"repeat": m["repeat"], "started": m["started"],
                 "power_limit_w": m["power_limit_w"],
                 "plugged_in": m.get("plugged_in"),
                 "power_plan": m.get("power_scheme", "").split("(")[-1].rstrip(")"),
                 "idle_w": m.get("idle_w_measured")})
out = pd.DataFrame(rows).set_index("repeat").join([sampler, cc, zeus, speed])
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(out.round(2))