"""Prompting baseline, LoRA SFT with answer-only loss, rejection sampling, and RFT.

    python -m reasoning.train eval    --model HuggingFaceTB/SmolLM2-135M-Instruct
    python -m reasoning.train sft     --model HuggingFaceTB/SmolLM2-135M-Instruct --out sft_adapter
    python -m reasoning.train sample  --adapter sft_adapter --k 8 --out rft_data.json
    python -m reasoning.train rft     --data rft_data.json --out rft_adapter
    python -m reasoning.train eval    --adapter rft_adapter
"""
from __future__ import annotations

import argparse
import json

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .task import is_correct, make_dataset, target_text

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SYSTEM = "Solve the problem step by step, then give the final number as <answer>N</answer>."


def prompt(tok, question: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load(model_name, adapter=None, train_lora_r=None):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"  # left padding so batched generation continues from the prompt
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEV)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train_lora_r is not None)
    elif train_lora_r:
        cfg = LoraConfig(r=train_lora_r, lora_alpha=2 * train_lora_r, target_modules="all-linear",
                         lora_dropout=0.05, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    return tok, model


@torch.no_grad()
def generate(tok, model, questions, n=1, temperature=0.0, max_new_tokens=96, batch=32):
    """Batched generation. Returns a list (per question) of n completions."""
    model.eval()
    out = []
    for i in range(0, len(questions), batch):
        chunk = [prompt(tok, q) for q in questions[i : i + batch]]
        enc = tok(chunk, return_tensors="pt", padding=True).to(DEV)
        sample = temperature > 0
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample,
                             temperature=temperature if sample else None, num_return_sequences=n,
                             pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [texts[j * n : (j + 1) * n] for j in range(len(chunk))]
    return out


def evaluate(tok, model, n=200):
    probs = make_dataset(n, seed=999)  # held-out seed
    outs = generate(tok, model, [p.question for p in probs])
    acc = sum(is_correct(o[0], p.answer) for o, p in zip(outs, probs)) / n
    print(f"accuracy {acc:.3f} on {n} held-out problems")
    return acc


def encode_example(tok, question, target, max_len=256):
    """Tokenize prompt + target; labels are -100 on the prompt so loss covers the answer only."""
    p_ids = tok(prompt(tok, question), add_special_tokens=False)["input_ids"]
    t_ids = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return ids, labels


def collate(tok, batch):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id)
    labels = torch.full((len(batch), L), -100)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):  # right padding for training
        ids[k, : len(i)], labels[k, : len(l)], attn[k, : len(i)] = torch.tensor(i), torch.tensor(l), 1
    return ids, labels, attn


def finetune(tok, model, pairs, epochs=3, lr=2e-4, bs=16):
    data = [encode_example(tok, q, t) for q, t in pairs]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(data)).tolist()
        for s in range(0, len(data), bs):
            ids, labels, attn = collate(tok, [data[i] for i in perm[s : s + bs]])
            loss = model(input_ids=ids.to(DEV), attention_mask=attn.to(DEV), labels=labels.to(DEV)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep} loss {loss.item():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["eval", "sft", "sample", "rft"])
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=8, help="samples per question for rejection sampling")
    a = ap.parse_args()
    torch.manual_seed(0)

    if a.stage == "eval":
        evaluate(*load(a.model, a.adapter))
    elif a.stage == "sft":
        tok, model = load(a.model, train_lora_r=8)
        finetune(tok, model, [(p.question, target_text(p)) for p in make_dataset(a.n, seed=0)])
        model.save_pretrained(a.out)
        evaluate(tok, model)
    elif a.stage == "sample":
        tok, model = load(a.model, a.adapter)
        probs = make_dataset(a.n, seed=1)
        outs = generate(tok, model, [p.question for p in probs], n=a.k, temperature=0.7)
        kept = []
        for p, cands in zip(probs, outs):
            good = [c.strip() for c in cands if is_correct(c, p.answer)]
            if good:
                kept.append({"question": p.question, "target": good[0]})
        print(f"kept {len(kept)}/{len(probs)} questions with at least one verified trace")
        json.dump(kept, open(a.out, "w"), indent=1)
    elif a.stage == "rft":
        tok, model = load(a.model, train_lora_r=16)
        data = json.load(open(a.data))
        finetune(tok, model, [(d["question"], d["target"]) for d in data])
        model.save_pretrained(a.out)
        evaluate(tok, model)


if __name__ == "__main__":
    main()
