# ade-lora

LoRA fine-tuning of Flan-T5 base to pull (drug, adverse effect) pairs out of medical case-report sentences, with baselines, a document-disjoint test set and an error analysis.

[![CI](https://github.com/Animesh352/ade-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/ade-lora/actions/workflows/ci.yml)

**In short:** a 26 MB LoRA adapter on a 248M-parameter model raises exact pair F1 on held-out abstracts from 0.220 (best prompting baseline) to 0.660, trained on 4 CPU cores. The test split shares no abstract with training, exact F1 comes with a 95% bootstrap interval, and the errors are broken down and partly audited by hand.

![Exact F1 by method with 95% bootstrap intervals](docs/figures/exact_f1.png)

## Task

Given one sentence from a PubMed case report, list every drug that the sentence says caused an adverse effect, together with that effect, or answer `none`.

```
Sentence: Pentazocine-induced fibrous myopathy and localized neuropathy.
Output:   drug: Pentazocine | effect: fibrous myopathy ; drug: Pentazocine | effect: neuropathy
```

The output is plain text because the T5 vocabulary has no curly braces, so JSON is not an option for this model.

## How it works

### Pipeline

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

The split is done by abstract, not by sentence, so no test abstract leaks wording or drug names into training. All five runs go through the same parser and scorer.

### One sentence through the model

```mermaid
flowchart LR
    s["Case-report sentence"] --> p["Prompt<br/>instruction + sentence"]
    p --> m["Flan-T5 base, frozen<br/>+ LoRA adapter on attention<br/>and MLP projections"]
    m --> t["Text answer<br/>drug: X | effect: Y ; ...<br/>or none"]
    t --> pr["Parser"]
    pr --> out["List of (drug, effect) pairs"]
```

## Results

| Run | Exact P | Exact R | Exact F1 (95% CI) | Lenient F1 | Detection F1 | Well-formed | Unseen-drug recall |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0.002 | 0.005 | 0.003 (0.000 to 0.006) | 0.004 | 0.306 | 0.818 | 0.008 |
| Few-shot (3 examples) | 0.031 | 0.057 | 0.040 (0.028 to 0.052) | 0.057 | 0.340 | 0.612 | 0.062 |
| QA pipeline | 0.160 | 0.353 | 0.220 (0.199 to 0.244) | 0.303 | 0.426 | 1.000 | 0.320 |
| LoRA, 1:1 negatives (first run) | 0.520 | 0.618 | 0.565 (0.532 to 0.600) | 0.665 | 0.767 | 0.999 | 0.539 |
| **LoRA, all negatives (this repo)** | **0.729** | **0.604** | **0.660 (0.626 to 0.697)** | **0.748** | **0.867** | **1.000** | **0.516** |

Test split: 2,010 sentences from 297 held-out PubMed abstracts (411 positive and 1,599 negative sentences, 649 unique gold pairs after normalization). No abstract in the test split contributes any sentence to training or validation.

What the columns mean:

- **Exact F1**: a predicted pair counts only if both the drug and the effect match a gold pair after lowercasing and whitespace cleanup. This is the headline number.
- **Lenient F1**: a predicted pair counts if its drug and effect each share at least one token with the same gold pair (each gold pair can be matched once).
- **Detection F1**: whether the model says anything at all for positive sentences and `none` for negative ones.
- **Well-formed**: share of outputs the parser could read.
- **Unseen-drug recall**: exact recall on the 128 test gold pairs whose drug never appears in a training pair.
- **95% CI**: percentile bootstrap over test sentences, 1,000 resamples.

The full error analysis is in [results/error_analysis.md](results/error_analysis.md). Per-sentence predictions for every run are in `results/*/predictions.jsonl`, and a hand audit of 40 false alarms from the first run is in [results/false_alarm_audit.md](results/false_alarm_audit.md).

### What the numbers say

![False alarms and misses, first run against the retrained model](docs/figures/first_run_vs_retrained.png)

- **LoRA helps a lot.** Exact F1 goes from 0.220 with the best prompting baseline to 0.660, and the confidence intervals do not overlap. The adapter trains 2.67% of the parameters.
- **The base model cannot do this task from a prompt.** Zero-shot it mostly copies the answer template back: 1,445 of 2,010 outputs were literally "drug: drug> | effect: effect>". Three examples barely help. Splitting the task into three plain questions works better but can only return one pair per sentence.
- **Training on every negative fixed most false alarms.** The first run sampled one negative per positive, while the test set has about four. It reported a pair on 227 of the 1,599 negative test sentences (detection precision 0.64). Training on all 13,403 training negatives cut that to 65 (precision 0.85) and raised exact F1 from 0.565 to 0.660, with no overlap between the intervals. The cost: detection recall fell from 0.97 to 0.89, so 47 positive sentences now get `none`, and training took 4.2 hours instead of 1.6.
- **Some false alarms are probably missing labels.** In a hand read of 40 of the first run's false alarms, 13 looked to me like real drug and adverse effect statements that the corpus leaves unannotated (for example "Atypical antipsychotic induced mild hypothermia."), 7 were arguable and 20 were real mistakes, mostly a treated condition read as a side effect. The retrained model still flags 10 of those 40: 4 of the 20 mistakes, but also 5 of the 13 likely missing labels. This is my judgment, not expert annotation, so I report the measured precision as is.
- **Recall drops as sentences get busier.** Exact recall is 0.77 for sentences with one gold pair, 0.56 with two and 0.41 with three or more.
- **Span boundaries cost about 0.09 F1.** Lenient F1 is 0.748 against 0.660 exact. Typical case: the model writes "baclofen withdrawal syndrome" where the gold effect is "withdrawal syndrome".
- **New drugs are harder.** Exact recall is 0.52 on drugs never seen in training against 0.63 on seen drugs.
- **Validation looked better than test.** Validation exact F1 was 0.67 after epoch 1 and 0.75 after epoch 2, but that subset was half positive. The test split keeps its natural mix, which is why its numbers are lower.

## Choices and why

| Choice | What | Why |
|---|---|---|
| Task | Drug and adverse effect pair extraction | Narrow, has a single right answer per sentence, and can be scored exactly. It is also a real step in pharmacovigilance pipelines. |
| Data | ADE-Corpus-V2 (Gurulingappa et al., 2012), original release files | Open and downloadable without an account. The original files keep PubMed IDs, which makes a document-level split possible. The Hugging Face copy drops them. |
| Split | 80/10/10 by PubMed ID, seed 13 | Sentences from the same abstract share drugs and wording. A sentence-level split would leak them into the test set and inflate scores. |
| Model | Flan-T5 base (248M parameters, Apache-2.0) | Small enough to fine-tune on 4 CPU cores (4.2 hours for the reported run). It is instruction-tuned, so the prompting baselines are a fair comparison and not a straw man. |
| Negatives | Every training negative (13,403, about 3.9 per positive) | Matches the test mix. The first run sampled 1:1 and produced 3.5 times as many false alarms on the test split. |
| Adapter | LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP projections | 6.8M trainable parameters (2.67% of the model). The adapter file is 26 MB. |
| Metric | Exact pair F1 | It is what a downstream database of drug and effect pairs would need. Lenient F1 is reported next to it so boundary disagreements are visible. |

## Baselines

All baselines use the same base model with no training:

- **Zero-shot**: the instruction alone.
- **Few-shot**: the instruction plus three fixed training examples (one with one pair, one with two pairs, one negative).
- **QA pipeline**: three plain questions per sentence (does it report an adverse drug effect? which drug? what effect?). Flan-T5 cannot follow the pair format zero-shot, so this is the strongest prompting baseline here. It can return at most one pair per sentence.

## Reproduce

Requires Python 3.11 or newer. Training runs on CPU (about 4.2 hours on 4 cores, peak about 8 GB RAM) or on a GPU.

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

The config loads `google/flan-t5-base` from the Hugging Face Hub. If the Hub is not reachable, `scripts/convert_t5x_flan_t5.py` rebuilds the same model from Google's public T5X checkpoint, and `--model PATH` points the scripts at it. That is how the numbers above were produced.

## Layout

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

## Limits

- Two training runs that differ only in the negative ratio, one seed each, two epochs on CPU. I did not tune other hyperparameters beyond fitting the run in memory, so these numbers are a floor for this setup, not a best case.
- I did not try a detection threshold or a separate negative filter, which could trade the remaining false alarms against recall.
- Exact match is strict, and the corpus has its own quirks (missing labels on some negatives, the same pair annotated twice with different casing). Lenient F1 and the audit are there to show how much that matters.
- The QA pipeline baseline returns at most one pair per sentence by design, which caps its recall.
- Validation during training used a fixed 300-sentence subset to keep CPU time down.
- Resuming from a checkpoint restores the optimizer, scheduler, batch order and torch RNG, but not the exact dropout state in the middle of an epoch, so a resumed run can differ slightly from an uninterrupted one. Neither reported run resumed.
- `transformers` is pinned below 5. Version 5 ties the T5 output layer to the input embeddings when loading, which breaks Flan-T5 checkpoints converted from T5X.

## Data and license

The code is MIT licensed. The corpus is not redistributed here; `scripts/download_data.py` fetches it from a public mirror of the original release at a pinned commit and checks SHA-256 hashes. I could not find an explicit license for ADE-Corpus-V2, so check its terms before reusing the data. Cite the corpus as:

> Gurulingappa H, Rajput AM, Roberts A, Fluck J, Hofmann-Apitius M, Toldo L. Development of a benchmark corpus to support the automatic extraction of drug-related adverse effects from medical case reports. Journal of Biomedical Informatics 45(5):885-892, 2012.

This is a portfolio and research project. It is not a medical device and its output should not be used for clinical or regulatory decisions.
