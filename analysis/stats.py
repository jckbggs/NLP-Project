import glob, json, os
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLIT = 3  # repeats <= SPLIT: CodeCarbon not inflated; later repeats: inflated
os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("results/raw/repeat_[0-9][0-9].csv")))
limits = {int(f.split("repeat_")[1][:2]): json.load(open(f))["power_limit_w"]
          for f in glob.glob("results/raw/repeat_[0-9][0-9]_meta.json")}
key = ["repeat", "precision", "batch_size", "n_new"]
cfg = ["precision", "batch_size", "n_new"]
w = df.pivot_table(index=key + ["arrangement"], columns="meter", values="joules")
w = w.join(df[df.meter == "nvml_counter"].set_index(key + ["arrangement"]).n_tokens).reset_index()
alone = [a for a in w.arrangement.unique() if "+" not in a and a != "all"][0]
groups = [(f"repeats 1-{SPLIT}", lambda r: r <= SPLIT), (f"repeats {SPLIT + 1}+", lambda r: r > SPLIT)]
tests = []

def add(test, group, a, b):
    pct = 100 * (a / b - 1)
    try:
        p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        p = np.nan
    tests.append(dict(test=test, group=group, n=len(a), mean_pct=pct.mean(),
                      median_abs_pct=pct.abs().median(), p=p))

#agreement with the inner counter, same window
for tool in ["nvml_sampled_100ms", "codecarbon", "zeus"]:
    for gname, sel in groups:
        d = w[sel(w.repeat)]
        if tool == "nvml_sampled_100ms":
            d = d[d.arrangement == "counter+sampled"]
        x = d[[tool, "nvml_counter"]].dropna()
        add(f"agreement: {tool}", gname, x[tool], x["nvml_counter"])

#overhead: inner counter with a tool vs counter alone, same repeat and config
wide = w.pivot_table(index=key, columns="arrangement", values="nvml_counter")
for arr in [c for c in wide.columns if c != alone]:
    for gname, sel in groups:
        x = wide[[arr, alone]].dropna()
        x = x[sel(x.index.get_level_values("repeat"))]
        add(f"overhead: {arr}", gname, x[arr], x[alone])

t = pd.DataFrame(tests)
ok = t.p.notna()
t.loc[ok, "p_holm"] = multipletests(t.p[ok], method="holm")[1]
t = t.round(4)
t.to_csv("results/tables/tests.csv", index=False)
print(t.to_string(index=False))

#noise: CV of counter-alone J/token across repeats, per config
a = w[w.arrangement == alone].copy()
a["jpt"] = a.nvml_counter / a.n_tokens
for label, sub in [("all repeats", a), ("30 W repeats only", a[a.repeat.map(limits) == 30])]:
    cv = sub.groupby(cfg).jpt.agg(lambda s: 100 * s.std() / s.mean())
    print(f"\nCV {label}: median {cv.median():.1f}%  (O2 target 5%)")
    cv.round(1).to_csv(f"results/tables/cv_{label.split()[0]}_{label.split()[1]}.csv")

#latency proxy: Spearman between J/token and s/token over the 12 configs, per repeat
c = df[(df.meter == "nvml_counter") & (df.arrangement == alone)].copy()
rhos = [stats.spearmanr(g.joules / g.n_tokens, g.work_seconds / g.n_tokens)[0]
        for _, g in c.groupby("repeat")]
print(f"\nSpearman latency vs energy per repeat: {np.round(rhos, 2)}  mean {np.mean(rhos):.2f}  (O5 target 0.90)")

#bland-Altman plots against the inner counter
for tool in ["nvml_sampled_100ms", "codecarbon", "zeus"]:
    x = w[[tool, "nvml_counter", "n_tokens", "repeat"]].dropna()
    pct = 100 * (x[tool] / x.nvml_counter - 1)
    mean_jpt = (x[tool] + x.nvml_counter) / 2 / x.n_tokens
    fig, ax = plt.subplots(figsize=(6, 4))
    early = x.repeat <= SPLIT
    ax.scatter(mean_jpt[early], pct[early], s=8, label=f"repeats 1-{SPLIT}")
    ax.scatter(mean_jpt[~early], pct[~early], s=8, label=f"repeats {SPLIT + 1}+")
    for y in (pct.mean(), pct.mean() + 1.96 * pct.std(), pct.mean() - 1.96 * pct.std()):
        ax.axhline(y, color="grey", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("mean of tool and counter (J/token)")
    ax.set_ylabel("difference from counter (%)")
    ax.set_title(f"Bland-Altman: {tool}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"results/figures/ba_{tool}.png", dpi=150)
    plt.close(fig)
print("\nfigures saved to results/figures")