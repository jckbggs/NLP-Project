import argparse
import hashlib
import json
import time

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

SEED = 42
PROMPT_LEN = 16
PAD_ID = 50256  # GPT-2 end-of-text id, used only as the padding id
DEVICE = "cuda"


def load_model(precision):
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE).eval()
    return model.half() if precision == "fp16" else model.float()


def load_prompts(path="configs/prompts.json"):
    with open(path) as f:
        return json.load(f)


def generate(model, batch, n_new):
    out = model.generate(
        batch,
        attention_mask=torch.ones_like(batch),
        do_sample=False,
        min_new_tokens=n_new,  # stops the end-of-text token ending a run early
        max_new_tokens=n_new,
        pad_token_id=PAD_ID,
    )
    assert out.shape[1] == PROMPT_LEN + n_new, out.shape
    return out


def run_all(model, prompts, batch_size, n_new):
    usable = (len(prompts) // batch_size) * batch_size  # 50 at bs=1, 48 at bs=8
    outs = []
    with torch.inference_mode():
        for i in range(0, usable, batch_size):
            batch = torch.tensor(prompts[i:i + batch_size], device=DEVICE)
            outs.append(generate(model, batch, n_new).cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-new", type=int, default=100, choices=[100, 500, 1000])
    ap.add_argument("--batch-size", type=int, default=1, choices=[1, 8])
    ap.add_argument("--precision", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--n-prompts", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = load_model(args.precision)
    prompts = load_prompts()[: args.n_prompts]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = run_all(model, prompts, args.batch_size, args.n_new)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    digest = hashlib.sha256(out.numpy().tobytes()).hexdigest()[:16]
    n_generated = out.shape[0] * args.n_new
    print("sample:", repr(tok.decode(out[0, PROMPT_LEN:PROMPT_LEN + 25])))
    print(f"sequences={out.shape[0]} tokens_generated={n_generated}")
    print(f"seconds={seconds:.1f} tokens_per_second={n_generated / seconds:.1f}")
    print("output_hash:", digest)


if __name__ == "__main__":
    main()