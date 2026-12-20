import time

import numpy as np
import pynvml
import torch

from meters import NvmlCounter, measure
from runner import load_model, load_prompts, run_all

pynvml.nvmlInit()
H = pynvml.nvmlDeviceGetHandleByIndex(0)
prompts = load_prompts()[:16]


def state():
    return (
        pynvml.nvmlDeviceGetTemperature(H, pynvml.NVML_TEMPERATURE_GPU),
        pynvml.nvmlDeviceGetClockInfo(H, pynvml.NVML_CLOCK_GRAPHICS),
    )


model = load_model("fp16")

print("\n[A] idle power, 60 s (model loaded, nothing running)")
c = NvmlCounter()
c.start()
time.sleep(60)
r = c.stop()
print(f"  idle: {r['joules'] / r['seconds']:.1f} W  ({r['joules']:.0f} J over {r['seconds']:.0f} s)")

print("\n[B] how often the energy counter changes (idle, 5 s)")
changes, last = [], None
end = time.perf_counter() + 5
while time.perf_counter() < end:
    v = pynvml.nvmlDeviceGetTotalEnergyConsumption(H)
    if v != last:
        changes.append(time.perf_counter())
        last = v
gaps = np.diff(changes) * 1000
print(f"  {len(changes)} changes, median gap {np.median(gaps):.1f} ms, max {gaps.max():.1f} ms")

print("\n[C] warm-up: 8 identical windows (batch 8, fp16, 500 tokens, 16 prompts)")
print("  run   joules  work_s     W  temp_C  clock_MHz")
for i in range(1, 9):
    res = measure([NvmlCounter()], lambda: run_all(model, prompts, 8, 500))["nvml_counter"]
    temp, clock = state()
    print(f"  {i:3d}  {res['joules']:7.1f}  {res['work_seconds']:6.2f}  "
          f"{res['joules'] / res['seconds']:4.1f}  {temp:6d}  {clock:9d}")

print("\n[D] time per config (16 prompts, 100 tokens, projected to 500 and 1000)")
del model
torch.cuda.empty_cache()
pass_seconds = 0.0
for precision in ("fp16", "fp32"):
    m = load_model(precision)
    run_all(m, prompts, 8, 20)  
    for bs in (1, 8):
        res = measure([NvmlCounter()], lambda: run_all(m, prompts, bs, 100))["nvml_counter"]
        w = res["work_seconds"]
        pass_seconds += w * (1 + 5 + 10)
        print(f"  {precision} bs={bs}: 100 tok {w:5.1f} s -> 500 tok ~{5 * w:5.0f} s, 1000 tok ~{10 * w:5.0f} s")
    del m
    torch.cuda.empty_cache()
print(f"\n  one pass over all 12 configs ~ {pass_seconds / 60:.1f} min")