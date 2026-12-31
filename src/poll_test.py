import threading, time
import pynvml, torch
from runner import load_model, load_prompts, run_all

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
prompts = load_prompts()[:16]
model = load_model("fp16")
for _ in range(2):
    run_all(model, prompts, 8, 500)  # warm-up

def poll(kind):
    if kind == "energy":
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    elif kind == "power":
        pynvml.nvmlDeviceGetPowerUsage(h)
    else:  # the other queries a tracker typically makes
        pynvml.nvmlDeviceGetUtilizationRates(h)
        pynvml.nvmlDeviceGetMemoryInfo(h)
        pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        pynvml.nvmlDeviceGetPowerUsage(h)
        pynvml.nvmlDeviceGetEnforcedPowerLimit(h)
        pynvml.nvmlDeviceGetComputeRunningProcesses(h)

def run(kind, interval):
    stop = threading.Event()
    def loop():
        while not stop.is_set():
            poll(kind)
            time.sleep(interval)
    time.sleep(20)
    run_all(model, prompts[:8], 8, 50)
    th = threading.Thread(target=loop, daemon=True) if kind else None
    torch.cuda.synchronize()
    e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    if th: th.start()
    run_all(model, prompts, 8, 500)
    torch.cuda.synchronize()
    e1, t1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    stop.set()
    if th: th.join()
    return (e1 - e0) / 1000 / (t1 - t0)

conds = [("alone", None, 0), ("energy 1s", "energy", 1.0), ("energy 0.1s", "energy", 0.1),
         ("energy 0.01s", "energy", 0.01), ("power 1s", "power", 1.0), ("misc 1s", "misc", 1.0)]
for r in range(3):
    print(f"round {r+1}: " + "  ".join(f"{n} {run(k, i):.1f} W" for n, k, i in conds))