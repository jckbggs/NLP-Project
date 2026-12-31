import glob, json
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("results/raw/repeat_[0-9][0-9].csv")))
c = df[df.meter == "nvml_counter"].copy()
c["watts"] = c.joules / c.work_seconds
key = ["repeat", "precision", "batch_size", "n_new"]
alone = [a for a in c.arrangement.unique() if "+" not in a and a != "all"][0]
base = c[c.arrangement == alone].set_index(key)[["joules", "work_seconds", "watts"]]
c = c.join(base, on=key, rsuffix="_base")
c["energy_ratio"] = c.joules / c.joules_base
c["time_ratio"] = c.work_seconds / c.work_seconds_base
c["watts_ratio"] = c.watts / c.watts_base
c = c[c.arrangement != alone]
for col in ["energy_ratio", "time_ratio", "watts_ratio"]:
    print(f"\n{col} (vs counter alone, same repeat/config)")
    print(c.pivot_table(index="repeat", columns="arrangement", values=col).round(3))

metas = {}
for f in sorted(glob.glob("results/raw/repeat_[0-9][0-9]_meta.json")):
    metas[f.split("repeat_")[1][:2]] = json.load(open(f))
keys = sorted({k for m in metas.values() for k in m} - {"started"})
print("\nmeta fields that differ between repeats:")
for k in keys:
    vals = {r: str(m.get(k)) for r, m in metas.items()}
    if len(set(vals.values())) > 1:
        print(k, vals)