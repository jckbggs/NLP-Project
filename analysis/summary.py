import glob

import pandas as pd

files = sorted(f for f in glob.glob("results/raw/repeat_*.csv") if "quick" not in f)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print("repeats loaded:", sorted(df.repeat.unique()))
cfg = ["precision", "batch_size", "n_new"]
key = ["repeat", "order"]

inner = df[df.meter == "nvml_counter"][key + ["joules"]].rename(columns={"joules": "inner_j"})
d = df.merge(inner, on=key)
d["pct_vs_inner"] = 100 * (d.joules - d.inner_j) / d.inner_j

print("\nAGREEMENT: tool vs inner counter, same window (%)")
print(d[d.meter != "nvml_counter"].groupby("meter").pct_vs_inner
      .agg(["mean", "std", "min", "max", "count"]).round(1))

s = d[d.meter.str.startswith("nvml_sampled")]
print("\nSAMPLER bias by output length (%)")
print(s.groupby("n_new").pct_vs_inner.agg(["mean", "min", "max", "count"]).round(1))

alone = (df[(df.meter == "nvml_counter") & (df.arrangement == "counter")]
         [["repeat"] + cfg + ["joules"]].rename(columns={"joules": "alone_j"}))
ov = (df[(df.meter == "nvml_counter") & (df.arrangement != "counter")]
      .merge(alone, on=["repeat"] + cfg))
ov["overhead_pct"] = 100 * (ov.joules - ov.alone_j) / ov.alone_j
print("\nOVERHEAD: inner counter with tools vs counter alone, same repeat (%)")
print(ov.groupby("arrangement").overhead_pct
      .agg(["mean", "std", "min", "max", "count"]).round(1))

a = df[(df.meter == "nvml_counter") & (df.arrangement == "counter")].copy()
a["j_per_token"] = a.joules / a.n_tokens
cv = a.groupby(cfg).j_per_token.agg(["mean", "std", "count"])
cv["cv_pct"] = 100 * cv["std"] / cv["mean"]
print("\nNOISE: counter alone, J per token (needs 2+ repeats for cv_pct)")
print(cv.round(4))