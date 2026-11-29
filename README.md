# PII Detection in Speech-to-Text Transcripts

A token-level NER model that tags personal information (credit cards, phone numbers, emails, names, cities, dates) in noisy STT-style transcripts, built under a hard latency budget of **p95 < 20 ms per utterance on CPU**.

I used a **CRF with handcrafted features** instead of a transformer. It runs at **0.28 ms p95**, about 70× under budget.

## Results

| Set | Macro-F1 | PII precision | PII recall | PII F1 |
|---|---|---|---|---|
| Dev | 1.000 | 1.000 | 1.000 | 1.000 |
| Stress (adversarial) | 0.580 | 0.559 | 0.570 | 0.564 |

| Latency | p50 | p95 | Target |
|---|---|---|---|
| CRF | 0.12 ms | 0.28 ms | < 20 ms |

Per-entity F1 on the stress set: credit card 0.975 · date 1.000 · person 0.773 · city 0.708 · email 0.000 · phone 0.026. The CRF does well on structured PII. It has trouble with spoken formats like "john dot doe at gmail" and digits read out as words, which is where a contextual model would help.

Full write-up, hyperparameters and trade-offs: **[SUBMISSION.md](SUBMISSION.md)**.

## Approach

- **Model:** `sklearn-crfsuite` CRF (L-BFGS, c1=0.5, c2=0.05, 200 iterations), with the `distilbert-base-uncased` tokenizer kept for pipeline compatibility
- **Features** (`features.py`): token shape, prefixes and suffixes, a ±3-token context window, regex hints for email/phone/card, and normalisation of spoken numbers ("double five", "triple oh")
- **Post-processing** (`predict.py`): merges fragmented spans and validates them with heuristics to cut false positives

## Run it

```bash
pip install -r requirements.txt

# Train (writes crf_model.pkl + tokenizer files to --out_dir)
python train.py --train train.jsonl --dev dev.jsonl --out_dir out

# Predict and evaluate
python predict.py --model_dir out --input dev.jsonl --output out/dev_pred.json
python eval_span_f1.py --gold dev.jsonl --pred out/dev_pred.json

# Stress test
python predict.py --model_dir out --input stress.jsonl --output out/stress_pred.json
python eval_span_f1.py --gold stress.jsonl --pred out/stress_pred.json

# Latency
python measure_latency.py --model_dir out --input dev.jsonl --runs 50
```

A trained model is already in the repo root, so you can skip training and pass `--model_dir .`.
