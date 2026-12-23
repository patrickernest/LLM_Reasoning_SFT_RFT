# LLM Reasoning Fine-Tuning with SFT and Rejection-Sampling RL

Teaches a small instruction model multi-step arithmetic with a verifiable answer format, and
compares prompting, SFT and rejection-sampling fine-tuning (RFT).

```
reasoning/task.py    templated multi-step problems with exact answers and a verifier
reasoning/train.py   batched generation, LoRA SFT with answer-only loss, rejection
                     sampling (k samples, keep verified traces), RFT, evaluation
```

```bash
pip install -r requirements.txt
python -m reasoning.train eval   --model HuggingFaceTB/SmolLM2-135M-Instruct
python -m reasoning.train sft    --out sft_adapter
python -m reasoning.train sample --adapter sft_adapter --k 8 --out rft_data.json
python -m reasoning.train rft    --data rft_data.json --out rft_adapter
python -m reasoning.train eval   --adapter rft_adapter
python -m pytest -q
```

> This code is an independent implementation written for this portfolio. It is separate from my graded course submission: it uses its own synthetic or public data and its own design, and contains no course starter code, datasets or handouts.

## Background: the coursework version

I first built this as graded coursework in the UT Austin M.S. in Artificial Intelligence. Results in this section come from that version; its code stays private as the course requires.

Taught a small LLM (**SmolLM2-360M**) multi-step unit-conversion reasoning, comparing prompting,
supervised fine-tuning (SFT) and rejection-sampling fine-tuning (RFT) on self-generated,
automatically verified reasoning traces.

### Approach

| Stage | Approach |
| --- | --- |
| Inference | Batched, padded generation for fast sampling |
| Prompting | Few-shot chain-of-thought |
| SFT | LoRA (rank 8) on 1,000 labeled examples, loss masked to answer tokens only |
| Data generation | 20 sampled reasoning traces per question (temperature 0.7), keeping only those whose final answer verifies |
| RFT | LoRA (rank 16) trained on the verified traces |

### Results

- **676 of 1,000** questions (68%) produced at least one correct trace in 20 samples, giving
  an RFT training set with no manual labeling.
- The other 32% shows the base model's capability gap even with 20 attempts.

### Tech

PyTorch, Hugging Face Transformers, PEFT/LoRA, SmolLM2.

## License

MIT, see `LICENSE`.
