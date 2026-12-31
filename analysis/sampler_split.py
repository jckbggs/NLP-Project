import glob, pandas as pd
df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("results/raw/repeat_[0-9][0-9].csv")))
w = df.pivot_table(index=["repeat", "precision", "batch_size", "n_new", "arrangement"],
                   columns="meter", values="joules")
w["bias"] = 100 * (w["nvml_sampled_100ms"] / w["nvml_counter"] - 1)
w = w.dropna(subset=["bias"]).reset_index()
print(w.pivot_table(index="repeat", columns="arrangement", values="bias").round(1))