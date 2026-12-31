import time
from meters import NvmlCounter, CodeCarbonMeter, measure
from runner import load_model, load_prompts, run_all

prompts = load_prompts()[:16]
model = load_model("fp16")
for _ in range(2):
    run_all(model, prompts, 8, 500)  # warm-up

def go(with_cc):
    meters = ([CodeCarbonMeter()] if with_cc else []) + [NvmlCounter()]
    time.sleep(20)
    run_all(model, prompts[:8], 8, 50)
    res = measure(meters, lambda: run_all(model, prompts, 8, 500))
    c = res["nvml_counter"]
    return c["joules"] / c["work_seconds"]

for i in range(5):
    a, b = go(False), go(True)
    print(f"round {i+1}: alone {a:.1f} W   with codecarbon {b:.1f} W   ratio {b/a:.3f}")