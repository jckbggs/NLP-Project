import argparse
import csv
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from itertools import product

import psutil
import pynvml
import torch
import transformers

from meters import CodeCarbonMeter, NvmlCounter, NvmlSampler, ZeusMeter, measure
from runner import load_model, load_prompts, run_all

warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("codecarbon").setLevel(logging.ERROR)

N_PROMPTS = 16
IDLE_W = 14.4  # from pilot.py [A]; re-measure if your setup changes
COOL_TO_C = 50
COOL_MAX_S = 60
PRECISIONS = ["fp16", "fp32"]
BATCH_SIZES = [1, 8]
N_NEWS = [100, 500, 1000]

# Meters start in list order and stop in reverse. The inner "nvml_counter" covers only the
# workload; "nvml_counter_outer" covers everything, including the other tools' start/stop.
ARRANGEMENTS = {
    "counter": lambda: [NvmlCounter()],
    "counter+sampled": lambda: [NvmlCounter("nvml_counter_outer"), NvmlSampler(0.1), NvmlCounter()],
    "counter+codecarbon": lambda: [NvmlCounter("nvml_counter_outer"), CodeCarbonMeter(), NvmlCounter()],
    "counter+zeus": lambda: [NvmlCounter("nvml_counter_outer"), ZeusMeter(), NvmlCounter()],
    "all": lambda: [NvmlCounter("nvml_counter_outer"), CodeCarbonMeter(), ZeusMeter(),
                    NvmlSampler(0.1), NvmlCounter()],
}
FIELDS = ["repeat", "order", "precision", "batch_size", "n_new", "reps", "arrangement",
          "meter", "joules", "seconds", "work_seconds", "n_tokens", "cpu_joules",
          "ram_joules", "n_samples", "wait_s", "temp_start", "temp_end", "clock_end"]

pynvml.nvmlInit()
H = pynvml.nvmlDeviceGetHandleByIndex(0)


def temp():
    return pynvml.nvmlDeviceGetTemperature(H, pynvml.NVML_TEMPERATURE_GPU)


def clock():
    return pynvml.nvmlDeviceGetClockInfo(H, pynvml.NVML_CLOCK_GRAPHICS)


def ver(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def text(x):
    return x.decode() if isinstance(x, bytes) else x


def cool_down():
    t0 = time.perf_counter()
    time.sleep(3)
    while temp() > COOL_TO_C and time.perf_counter() - t0 < COOL_MAX_S:
        time.sleep(2)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--quick", action="store_true", help="100-token configs only")
    ap.add_argument("--expect-limit-w", type=float, default=120.0)
    args = ap.parse_args()

    os.makedirs("results/raw", exist_ok=True)
    tag = f"repeat_{args.repeat:02d}" + ("_quick" if args.quick else "")
    final = f"results/raw/{tag}.csv"
    part = final + ".part"
    if os.path.exists(final):
        sys.exit(f"{final} already exists; delete it to redo this repeat")

    seed = 1000 + args.repeat
    n_news = [100] if args.quick else N_NEWS
    prompts = load_prompts()[:N_PROMPTS]
    models = {p: load_model(p) for p in PRECISIONS}
    torch.manual_seed(seed)

    units = list(product(PRECISIONS, BATCH_SIZES, n_news, ARRANGEMENTS))
    random.Random(seed).shuffle(units)

    meta = {
        "repeat": args.repeat, "quick": args.quick, "shuffle_seed": seed,
        "n_prompts": N_PROMPTS, "idle_w_assumed": IDLE_W, "cool_to_c": COOL_TO_C,
        "gpu": text(pynvml.nvmlDeviceGetName(H)),
        "driver": text(pynvml.nvmlSystemGetDriverVersion()),
        "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(H) / 1000,
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "codecarbon": ver("codecarbon"), "zeus": ver("zeus"),
        "nvidia-ml-py": ver("nvidia-ml-py"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Pre-flight checks: stop before a repeat is contaminated by the laptop's state.
    if abs(meta["power_limit_w"] - args.expect_limit_w) > 1:
        sys.exit(f"GPU power limit is {meta['power_limit_w']} W, expected "
                 f"{args.expect_limit_w} W. Fix the laptop power mode "
                 f"(or pass --expect-limit-w to run on purpose).")
    c = NvmlCounter()
    c.start()
    time.sleep(5)
    r = c.stop()
    idle_w = r["joules"] / r["seconds"]
    if idle_w > IDLE_W + 4:
        sys.exit(f"GPU idle power is {idle_w:.1f} W (expected about {IDLE_W} W): "
                 f"something else is using the GPU. Close other programs and retry.")
    meta["idle_w_measured"] = round(idle_w, 1)
    battery = psutil.sensors_battery()
    meta["plugged_in"] = None if battery is None else battery.power_plugged
    meta["power_scheme"] = subprocess.run(
        ["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    meta["displays"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=display_active, display_mode", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    with open(f"results/raw/{tag}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"checks passed: limit {meta['power_limit_w']} W, idle {idle_w:.1f} W, "
          f"plugged in: {meta['plugged_in']}")
    print("warm-up (2 discarded windows)...")
    for _ in range(2):
        run_all(models["fp16"], prompts, 8, 500)

    with open(part, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, (prec, bs, n_new, arr) in enumerate(units, 1):
            model = models[prec]
            reps = 4 if (bs == 8 and n_new == 100) else 1
            meters = ARRANGEMENTS[arr]()  # built before timing: CodeCarbon set-up is slow
            waited = cool_down()
            run_all(model, prompts[:8], 8, 50)  # untimed pre-roll to ramp clocks up
            t_start = temp()
            info = {}

            def work():
                for _ in range(reps):
                    run_all(model, prompts, bs, n_new)
                info["temp"], info["clock"] = temp(), clock()  # read while still under load

            res = measure(meters, work)
            t_end, c_end = info["temp"], info["clock"]
            for name, r in res.items():
                w.writerow({
                    "repeat": args.repeat, "order": i, "precision": prec, "batch_size": bs,
                    "n_new": n_new, "reps": reps, "arrangement": arr, "meter": name,
                    "joules": r["joules"], "seconds": r["seconds"],
                    "work_seconds": r["work_seconds"], "n_tokens": reps * N_PROMPTS * n_new,
                    "cpu_joules": r.get("cpu_joules", ""), "ram_joules": r.get("ram_joules", ""),
                    "n_samples": r.get("n_samples", ""), "wait_s": round(waited, 1),
                    "temp_start": t_start, "temp_end": t_end, "clock_end": c_end,
                })
            f.flush()
            c = res["nvml_counter"]
            print(f"[{i}/{len(units)}] {prec} bs={bs} n={n_new} {arr}: "
                  f"{c['joules']:.0f} J, work {c['work_seconds']:.1f} s, "
                  f"temp {t_start}->{t_end}, clock {c_end}, waited {waited:.0f} s")
    os.replace(part, final)
    print("done:", final)


if __name__ == "__main__":
    main()