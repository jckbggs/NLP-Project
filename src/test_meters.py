from meters import CodeCarbonMeter, NvmlCounter, NvmlSampler, ZeusMeter, measure
from runner import load_model, load_prompts, run_all

prompts = load_prompts()[:16]
model = load_model("fp16")


def work():
    run_all(model, prompts, 8, 500)


print("warm-up")
run_all(model, prompts, 8, 100)
work()


def show(title, results):
    print("\n" + title)
    for name, r in results.items():
        extra = {k: round(v, 1) for k, v in r.items() if k not in ("joules", "seconds")}
        print(f"  {name:20s} {r['joules']:8.1f} J  {r['seconds']:6.2f} s  "
              f"{r['joules'] / r['seconds']:5.1f} W  {extra}")


makers = {
    "counter": NvmlCounter,
    "sampled": lambda: NvmlSampler(0.1),
    "codecarbon": CodeCarbonMeter,
    "zeus": ZeusMeter,
}
for label, make in makers.items():
    show(f"{label} alone", measure([make()], work))

show("all four together",
     measure([NvmlCounter(), NvmlSampler(0.1), CodeCarbonMeter(), ZeusMeter()], work))