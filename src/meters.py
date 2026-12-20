import threading
import time

import pynvml
import torch
from codecarbon import OfflineEmissionsTracker
from zeus.monitor import ZeusMonitor

GPU = 0
KWH_TO_J = 3.6e6


def _sync():
    torch.cuda.synchronize()


class NvmlCounter:
    """Reference: difference of the NVML total energy counter."""

    def __init__(self, name="nvml_counter"):
        self.name = name
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(GPU)

    def start(self):
        _sync()
        self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
        self.t0 = time.perf_counter()

    def stop(self):
        _sync()
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
        t1 = time.perf_counter()
        return {"joules": (e1 - self.e0) / 1000.0, "seconds": t1 - self.t0}


class NvmlSampler:
    """Polls NVML power in a background thread and integrates it over time."""

    def __init__(self, interval_s=0.1):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(GPU)
        self.interval = interval_s
        self.name = f"nvml_sampled_{int(interval_s * 1000)}ms"

    def _read(self):
        return time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.samples.append(self._read())

    def start(self):
        _sync()
        self.samples = [self._read()]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        _sync()
        self._stop.set()
        self._thread.join()
        self.samples.append(self._read())
        t, p = zip(*self.samples)
        joules = sum(0.5 * (p[i] + p[i + 1]) * (t[i + 1] - t[i]) for i in range(len(t) - 1))
        return {"joules": joules, "seconds": t[-1] - t[0], "n_samples": len(t)}


class CodeCarbonMeter:
    """Create a NEW instance for every window."""
    name = "codecarbon"

    def __init__(self, measure_power_secs=1):
        self.tracker = OfflineEmissionsTracker(
            country_iso_code="GBR",
            measure_power_secs=measure_power_secs,
            gpu_ids=[GPU],
            save_to_file=False,
            log_level="error",
            allow_multiple_runs=True,
        )

    def start(self):
        _sync()
        self.t0 = time.perf_counter()
        self.tracker.start()

    def stop(self):
        _sync()
        self.tracker.stop()
        t1 = time.perf_counter()
        d = self.tracker.final_emissions_data
        return {
            "joules": d.gpu_energy * KWH_TO_J,  # GPU only, to compare with the others
            "seconds": t1 - self.t0,
            "cpu_joules": d.cpu_energy * KWH_TO_J,
            "ram_joules": d.ram_energy * KWH_TO_J,
        }


class ZeusMeter:
    name = "zeus"
    _monitor = None

    def __init__(self):
        if ZeusMeter._monitor is None:
            ZeusMeter._monitor = ZeusMonitor(gpu_indices=[GPU], sync_execution_with="torch")

    def start(self):
        ZeusMeter._monitor.begin_window("w", sync_execution=True)

    def stop(self):
        m = ZeusMeter._monitor.end_window("w", sync_execution=True)
        return {"joules": m.total_energy, "seconds": m.time}


def measure(meters, fn):
    """Run fn() once with all meters active; nested so the first started stops last."""
    for m in meters:
        m.start()
    w0 = time.perf_counter()
    fn()
    _sync()
    work_seconds = time.perf_counter() - w0  # workload only, excludes tool start-up
    results = {}
    for m in reversed(meters):
        results[m.name] = m.stop()
    for r in results.values():
        r["work_seconds"] = work_seconds
    return results