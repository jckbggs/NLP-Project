import sys

import pandas as pd

df = pd.read_csv(sys.argv[1])
cfg = ["precision", "batch_size", "n_new"]

inner = df[df.meter == "nvml_counter"][["order", "joules"]].rename(columns={"joules": "inner_j"})
d = df.merge(inner, on="order")
d["pct_vs_inner"] = 100 * (d.joules - d.inner_j) / d.inner_j

print("\nAGREEMENT: each tool vs the inner counter in the same window (%)")
agree = d[d.meter != "nvml_counter"].groupby("meter").pct_vs_inner.agg(["mean", "min", "max", "count"])
print(agree.round(1))

alone = (df[(df.meter == "nvml_counter") & (df.arrangement == "counter")]
         .groupby(cfg).joules.mean().rename("alone_j"))
ov = df[(df.meter == "nvml_counter") & (df.arrangement != "counter")].join(alone, on=cfg)
ov["overhead_pct"] = 100 * (ov.joules - ov.alone_j) / ov.alone_j

print("\nOVERHEAD: inner counter with tools running vs counter alone (%)")
print(ov.groupby("arrangement").overhead_pct.agg(["mean", "min", "max", "count"]).round(1))