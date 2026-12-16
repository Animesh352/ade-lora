# ade-lora

[![CI](https://github.com/Animesh352/ade-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/ade-lora/actions/workflows/ci.yml)

Fine-tunes Flan-T5 base with LoRA to extract (drug, adverse effect) pairs from sentences in medical case reports. Exact pair F1 on held-out abstracts is 0.660, against 0.220 for the best prompting baseline.

![Exact F1 by method with 95% bootstrap intervals](docs/figures/exact_f1.png)

## Task

Input is one sentence from a PubMed case report. Output is every drug and adverse effect pair in it, or `none`.

```
Sentence: Pentazocine-induced fibrous myopathy and localized neuropathy.
Output:   drug: Pentazocine | effect: fibrous myopathy ; drug: Pentazocine | effect: neuropathy
```

The output is plain text because the T5 vocabulary has no curly braces, which rules out JSON.

## Setup

Requires Python 3.11 or newer. Training takes about 4.2 hours on 4 CPU cores with 8 GB RAM, and also runs on a GPU.

```bash
pip install -e ".[train,dev]"
python scripts/download_data.py              # ADE-Corpus-V2, checksums verified
pytest -q                                    # unit tests, no model needed

# train (resumes from runs/.../checkpoint.pt if interrupted)
python -m adelora.train --config configs/flan_t5_base_lora.toml

# evaluate on the test split
python -m adelora.evaluate --config configs/flan_t5_base_lora.toml --mode lora --split test --out results/lora
python -m adelora.evaluate --config configs/flan_t5_base_lora.toml --mode qa-pipeline --split test --out results/qa_pipeline
python -m adelora.evaluate --config configs/flan_t5_base_lora.toml --mode few-shot --split test --out results/few_shot
python -m adelora.evaluate --config configs/flan_t5_base_lora.toml --mode zero-shot --split test --out results/zero_shot

# optional: the 1:1 first run, for comparison
python -m adelora.train --config configs/flan_t5_base_lora_1to1.toml
python -m adelora.evaluate --config configs/flan_t5_base_lora_1to1.toml --mode lora --split test --out results/lora_1to1

# results table and error analysis
python -m adelora.analysis --runs results/zero_shot results/few_shot results/qa_pipeline results/lora_1to1 results/lora \
    --focus results/lora --config configs/flan_t5_base_lora.toml --out results/error_analysis.md

# README figures (reads results/*/metrics.json and results/error_analysis.md)
pip install -e ".[figures]"
python scripts/make_figures.py
```

The config loads `google/flan-t5-base` from the Hugging Face Hub. Without Hub access, `scripts/convert_t5x_flan_t5.py` builds the same model from Google's T5X checkpoint, and `--model PATH` points the scripts at it. The results below used the converted checkpoint.

## Method

```mermaid
flowchart LR
    raw["ADE-Corpus-V2<br/>original release files"] --> dl["download_data.py<br/>SHA-256 checked"]
    dl --> split["Split by PubMed ID<br/>80 / 10 / 10, seed 13"]
    split --> train["Train<br/>2,378 abstracts<br/>16,850 sentences"]
    split --> val["Validation<br/>300-sentence subset"]
    split --> test["Test<br/>297 abstracts<br/>2,010 sentences"]
    train --> lora["LoRA training<br/>Flan-T5 base, r = 16<br/>2 epochs on CPU"]
    val --> lora
    lora --> adapter["Adapter<br/>6.8M params, 26 MB"]
    adapter --> infer["Generate answers<br/>for every test sentence"]
    test --> infer
    test --> base["Baselines, no training<br/>zero-shot, few-shot,<br/>QA pipeline"]
    infer --> parse["Parse text into<br/>(drug, effect) pairs"]
    base --> parse
    parse --> score["Score<br/>exact, lenient, detection,<br/>bootstrap 95% CI"]
    score --> errors["Error analysis<br/>and false alarm audit"]
```

- Data: ADE-Corpus-V2, split 80/10/10 by PubMed ID so that sentences from one abstract stay in one split.
- Model: Flan-T5 base (248M parameters) with LoRA on all attention and MLP projections (r=16, alpha=32, dropout 0.05). 6.8M trainable parameters.
- Training: 2 epochs on all positive and negative sentences.

The baselines use the same base model without training:

- Zero-shot: instruction only.
- Few-shot: instruction plus three training examples.
- QA pipeline: three questions per sentence (is there an adverse effect, which drug, what effect). Returns at most one pair per sentence.

## Results

| Run | Exact P | Exact R | Exact F1 (95% CI) | Lenient F1 | Detection F1 | Well-formed | Unseen-drug recall |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0.002 | 0.005 | 0.003 (0.000 to 0.006) | 0.004 | 0.306 | 0.818 | 0.008 |
| Few-shot (3 examples) | 0.031 | 0.057 | 0.040 (0.028 to 0.052) | 0.057 | 0.340 | 0.612 | 0.062 |
| QA pipeline | 0.160 | 0.353 | 0.220 (0.199 to 0.244) | 0.303 | 0.426 | 1.000 | 0.320 |
| LoRA, 1:1 negatives (first run) | 0.520 | 0.618 | 0.565 (0.532 to 0.600) | 0.665 | 0.767 | 0.999 | 0.539 |
| **LoRA, all negatives (this repo)** | **0.729** | **0.604** | **0.660 (0.626 to 0.697)** | **0.748** | **0.867** | **1.000** | **0.516** |

The test split has 2,010 sentences from 297 abstracts (411 positive, 1,599 negative).

- Exact: drug and effect both match a gold pair after lowercasing and whitespace cleanup.
- Lenient: drug and effect each share at least one token with the gold pair.
- Detection: whether the model reports any pair for a sentence.
- Unseen-drug recall: exact recall on the 128 gold pairs whose drug is not in the training pairs.
- Intervals are percentile bootstrap over test sentences with 1,000 resamples.

![False alarms and misses, first run against the retrained model](docs/figures/first_run_vs_retrained.png)

The first run sampled one negative per positive and reported a pair on 227 of the 1,599 negative test sentences. Training on all negatives brought that down to 65 and raised exact F1 from 0.565 to 0.660. Detection recall dropped from 0.97 to 0.89.

Exact recall is 0.77 on sentences with one gold pair, 0.56 with two and 0.41 with three or more.

I read 40 of the first run's false alarms. 13 looked like real adverse effects that the corpus does not label, 7 were arguable and 20 were model errors. See [results/false_alarm_audit.md](results/false_alarm_audit.md) for the sentences and [results/error_analysis.md](results/error_analysis.md) for the full breakdown.

## Known issues

- Hyperparameters were not tuned, and each configuration was run with one seed.
- Validation uses a fixed 300-sentence subset that is half positive, so validation F1 (0.75) is higher than test F1.
- `transformers` is pinned below 5. Version 5 ties the T5 output layer to the input embeddings on load, which breaks checkpoints converted from T5X.
- A resumed run can differ slightly from an uninterrupted one because dropout state is not saved mid-epoch.

## Project structure

```
configs/                run configs (TOML): the reported run and the 1:1 first run
scripts/                data download, T5X checkpoint converter, README figures
src/adelora/data.py     corpus loading, document-level split, negative sampling
src/adelora/fmt.py      prompt, target format and output parser
src/adelora/metrics.py  exact and lenient pair scores, detection scores
src/adelora/train.py    LoRA training with checkpoint and resume
src/adelora/evaluate.py baselines and adapter evaluation
src/adelora/analysis.py results table and error breakdown
results/                metrics, predictions, training log and error analysis
docs/figures/           charts used in this README
tests/                  unit tests for data, format, metrics and the bootstrap
```

## Data

[ADE-Corpus-V2](https://doi.org/10.1016/j.jbi.2012.04.008) is downloaded by `scripts/download_data.py` and is not included in this repo. The release has no license file that I could find, so check the terms before reusing it.

Gurulingappa et al., "Development of a benchmark corpus to support the automatic extraction of drug-related adverse effects from medical case reports", Journal of Biomedical Informatics 45(5), 2012.

## License

MIT
