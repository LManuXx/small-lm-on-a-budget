# small-lm-on-a-budget

Training the best small language model I can for Spanish, Catalan, Galician and Basque under a hard compute cap of **3 × 10¹⁷ FLOPs**. Built for [Parámetro MiniGolfo](https://github.com/cervanteslabs/parametro-golfo), an open pre-training competition run by CervantesLabs.

**Read the book:** [De cero a entrenar un LLM](https://lmanuxx.github.io/small-lm-on-a-budget/) (in Spanish) includes 27 chapters, interactive experiments, four Python labs and a research seminar. It explains, from zero, how an LLM works, how training is measured and budgeted, and every change I tried, including the ones that made things worse.

## Results

The score is bits per byte (BPB) on a frozen held-out set of 600 documents, weighted 40 % Spanish and 20 % each for Catalan, Galician and Basque. Lower is better.

| Version | Model | Training tokens | Official BPB | Status |
|---|---|---:|---:|---|
| Official baseline | Dense Transformer, 97.6 M params | 500 M | 1.1688 | Reference |
| **R5** | Dense Transformer, 98 M params, copy pointer, per-document masking | 500 M | **1.0407** | Submitted ([#92](https://github.com/cervanteslabs/parametro-golfo/pull/92)), 4th place on submission day |
| R6 | R5 + 8 ablated changes, 3 kept | — | — | Research step, not submitted |
| R7 | Fine-grained MoE: 217 M total / 20.7 M active params, hashed n-gram memory | 1,900 M | 0.9584 | Unranked: on 30 Dec 2026 the organizers capped training data at the first 500,000 rows, and R7 read 1.9 M |
| R8 | MoE, 490 M total / 59.1 M active, 8 hashed lexical tables, 500,000 rows × 1.5 epochs | 750 M | 0.9931 | Submitted ([#196](https://github.com/cervanteslabs/parametro-golfo/pull/196)), first entry under the 500,000-row rule |
| **R9** | R8 with a wider trunk (633 M total / 53.2 M active), Memory Mosaics and AdEMAMix on dense weights | 750 M | **0.9700** | Submitted ([#238](https://github.com/cervanteslabs/parametro-golfo/pull/238)); would place 6th in the per-person ranking of 31 Dec 2026. 17 % better than the baseline |

All numbers come from the files in [`results/`](results/).

## What is in here

| Path | Contents |
|---|---|
| [`book/`](book/) | The guide, as an [mdBook](https://rust-lang.github.io/mdBook/). Published to GitHub Pages by [`.github/workflows/book.yml`](.github/workflows/book.yml) |
| [`golfo/`](golfo/) | All training code. `r5/`, `r6/`, `r7/` and `r8/` (R8 and R9) are self-contained recipes, each with a README, a FLOP budget check and correctness tests. The root files are the early R0–R4 test bench |
| [`results/`](results/) | Summary tables only: R0–R3 comparison, the R5 official evaluation, the 23-run R6 ablation table, the R7 test and official evaluations, and the R8 and R9 official evaluations |
| [`research/`](research/) | Strategy notes and literature reviews written while planning each version (Spanish) |

Model weights live on Hugging Face ([R5](https://huggingface.co/lmanuxx/r5-minigolfo-s101), [R8](https://huggingface.co/lmanuxx/r8-minigolfo-s101), [R9](https://huggingface.co/lmanuxx/r9-minigolfo-s101)). Training data and checkpoints are not stored here.

## Engineering highlights

- **Exact compute accounting.** Each recipe counts the FLOPs of every part (matmuls, attention, n-gram branch, optimizer, EMA) and refuses to start above the cap.
- **Leak tests before every run.** Small fp32 models check that probabilities sum to 1, that no position sees the future or the previous document, that the training loss matches the Hugging Face model the evaluator loads, and that the fast MoE kernel (`grouped_mm`) matches a plain loop. These tests found a real cross-document leak in R5.
- **Predicting the official score.** An internal validation set tracks the official exam within ~10 mBPB. From the half-way curve we predicted 0.993 for R8 and 0.970 for R9; they scored 0.9931 and 0.9700.
- **Controlled ablations.** Same compute, same seed, a control in every batch, and a second seed to measure noise (1–2 mBPB). The headline R6 finding is that the eight changes together were worse than none, while the best three together beat the sum of their parts.
- **From a laptop GPU to the cloud.** Ablations run on an 8 GB RTX 4060. Full runs go to Colab (L4 / A100), with resumable checkpoints and sha256 checks that the notebook runs exactly the local code.

## Reproducing

The code expects the official repository cloned next to `golfo/`, as `repo-oficial/`, for the tokenizer and the evaluator:

```bash
git clone https://github.com/cervanteslabs/parametro-golfo repo-oficial
python -m venv .venv && . .venv/bin/activate
pip install torch "transformers>=4.57,<5" lm_eval==0.4.13 datasets
python golfo/r8/comprobar_r9.py                                   # correctness tests
python golfo/r8/train_r8.py --nombre prueba --frac 0.03 --micro 8 # 3 % compute test
```

Each recipe's README lists its exact commands, budget and evaluation steps.

## Author

Manuel Neto, Embedded Linux Developer. Website and interactive CV: [lmanuxx.github.io](https://lmanuxx.github.io)

## Credits

This is my own implementation, but many ideas come from other competitors and from published work. See [NOTICE](NOTICE) for the full list.

## License

[Apache-2.0](LICENSE).
