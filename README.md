# Nano Decoder LM — Pretrain → SFT / LoRA

From-scratch **decoder-only Transformer** for causal language modeling, then **supervised fine-tuning** (response-only loss) and **LoRA** for structured-to-text generation on [WebNLG](https://synalp.gitlabpages.inria.fr/webnlg-challenge/).

Built for depth: Grouped-Query Attention, RoPE, KV cache, weight tying, AMP training, and a Full-SFT vs LoRA ablation with corpus BLEU / ROUGE-L.

## Results (WebNLG DEV, 1,665 inputs)

Metric = mean of corpus SacreBLEU (13a) and ROUGE-L F1 (best reference, no stemming).

| Checkpoint | BLEU | ROUGE-L | (BLEU+ROUGE-L)/2 |
|---|---:|---:|---:|
| Base (pretrained LM only) | 0.36 | 6.34 | **3.35** |
| LoRA SFT (`r=8`, `α=16`, `q_proj`/`v_proj`) | 28.02 | 50.22 | **39.12** |
| Full SFT + invent-entity aug. | 62.03 | 73.35 | **67.69** |

Pretrain (held-out test): **char-level perplexity 2.24** (≤ 3.5 target). Model size: **~58.9M** parameters (12 × 512d, GQA 8 query / 2 KV heads, GPT-2 tokenizer, context 512).

Raw metric dumps: [`results/`](results/).

## Architecture

- Decoder-only Transformer: 12 layers, `d_model=512`, `d_ff=2048`, GELU FFN, pre-norm
- **GQA** (8/2) + **RoPE** + causal masking + **KV cache** for autoregressive decode
- Weight-tied input/output embeddings
- NumPy reference attention in `mytorch/` (SDPA / MHA / GQA / MQA)
- PyTorch training stack in `lmcore/` (datasets, trainers, LoRA, sequence generator)

## Layout

```
lmcore/     # model, data, trainers, decoding, LoRA
mytorch/    # NumPy attention primitives
configs/    # example SFT/LoRA YAML
results/    # DEV metrics for base / full SFT / LoRA
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Point training scripts at your token shards + WebNLG prep, then:
# - pretrain causal LM
# - full SFT with response-token CE (prompt labels = -100)
# - LoRA SFT from the same pretrained checkpoint
```

See `configs/webnlg_sft.example.yaml` for a starting hyperparameter set (AdamW 1e-4, AMP, grad accum 8, LoRA r=8).

## Notes

- No pretrained Hugging Face LMs are used; the decoder is trained from scratch.
- Checkpoints and raw datasets are not shipped in this repo (size / license). Metrics above are reproducible from local runs with the same protocol.
