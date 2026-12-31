import glob
import numpy as np, pandas as pd
import torch
from scipy import stats
from torch.utils.flop_counter import FlopCounterMode
from runner import load_model, load_prompts, run_all

prompts = load_prompts()
rows = []
for prec in ["fp16", "fp32"]:
    model = load_model(prec)
    for bs in [1, 8]:
        for n_new in [100, 500, 1000]:
            with FlopCounterMode(display=False) as fc:
                run_all(model, prompts[:bs], bs, n_new)
            rows.append(dict(precision=prec, batch_size=bs, n_new=n_new,
                             flops_per_token=fc.get_total_flops() / (bs * n_new)))
            print(rows[-1])
    del model
    torch.cuda.empty_cache()
fl = pd.DataFrame(rows)
fl.to_csv("results/tables/flops.csv", index=False)

cfg = ["precision", "batch_size", "n_new"]
df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("results/raw/repeat_[0-9][0-9].csv")))
c = df[df.meter == "nvml_counter"]
alone = [a for a in c.arrangement.unique() if "+" not in a and a != "all"][0]
c = c[c.arrangement == alone].copy()
c["jpt"] = c.joules / c.n_tokens
c = c.merge(fl, on=cfg)

def rho(g):
    return stats.spearmanr(g.flops_per_token, g.jpt)[0]

per_rep = c.groupby("repeat").apply(rho)
print("\nSpearman, FLOPs/token vs J/token, all 12 configs, per repeat:")
print(per_rep.round(2).to_string(), f"\nmean {per_rep.mean():.2f}  (O5 target 0.90)")
for prec, g in c.groupby("precision"):
    r = g.groupby("repeat").apply(rho)
    print(f"within {prec} (6 configs): mean {r.mean():.2f}")