import sys
import pynvml
import torch

print("python:", sys.executable)
print("torch cuda:", torch.cuda.is_available())
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
print(pynvml.nvmlDeviceGetName(h))
print("energy mJ:", pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
print("power mW:", pynvml.nvmlDeviceGetPowerUsage(h))