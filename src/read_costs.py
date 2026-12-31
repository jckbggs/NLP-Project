import time, pynvml
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
time.sleep(5)
print("gap_s  reads   J      s      W    J/read")
for gap in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
    n = max(5, int(5 / gap))
    e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    for _ in range(n):
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        time.sleep(gap)
    e1, t1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    j = (e1 - e0) / 1000
    print(f"{gap:5}  {n:5}  {j:6.1f}  {t1 - t0:5.2f}  {j / (t1 - t0):6.1f}  {j / n:6.2f}")
    time.sleep(3)