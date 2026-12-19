import json
import random

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

SEED = 42
N_PROMPTS = 50
PROMPT_LEN = 16

tok = AutoTokenizer.from_pretrained("gpt2")
rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

candidates = []
for text in rows["text"]:
    text = text.strip()
    if not text or text.startswith("="):  # skip blank lines and headings
        continue
    ids = tok(text, truncation=True, max_length=PROMPT_LEN)["input_ids"]
    if len(ids) == PROMPT_LEN:
        candidates.append(tuple(ids))

unique = [list(c) for c in dict.fromkeys(candidates)]  # drop duplicates, keep order
print("candidate prompts:", len(unique))

prompts = random.Random(SEED).sample(unique, N_PROMPTS)

Dataset.from_dict({"input_ids": prompts}).save_to_disk("data/prompts")
with open("configs/prompts.json", "w") as f:
    json.dump(prompts, f)

# checks
assert len(prompts) == N_PROMPTS
assert all(len(p) == PROMPT_LEN for p in prompts)
for p in prompts[:3]:
    print(repr(tok.decode(p)))
print("saved", len(prompts), "prompts of", PROMPT_LEN, "tokens")