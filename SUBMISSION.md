# PII NER Assignment Submission

## 1. Code Updates
- **CRF Implementation**: Due to Torch version issues, I implemented a CRF (Conditional Random Fields) based solution using `sklearn-crfsuite`.
- **Feature Engineering**: Created a robust feature extraction module (`src/features.py`) that includes:
    - Basic token features (lower, shape, prefix/suffix).
    - Context window features (+/- 3 tokens).
    - Regex-based hints for EMAIL, PHONE, CREDIT_CARD.
    - Number normalization (handling "double", "triple", spoken digits).
    - Domain extension detection for emails.
- **Prediction Logic**: 
    - Implemented `merge_spans` to handle fragmented entities (e.g., phone numbers with spaces).
    - Added heuristic validators to reduce false positives for EMAIL, PHONE, and CREDIT_CARD.

## 2. Model & Tokenizer
- **Model**: CRF (`sklearn-crfsuite`) with L-BFGS algorithm.
- **Tokenizer**: `distilbert-base-uncased` (used for tokenization to maintain compatibility with the original pipeline, though embeddings weren't used).

## 3. Key Hyperparameters
- **CRF c1 (L1 regularization)**: 0.5
- **CRF c2 (L2 regularization)**: 0.05
- **Max Iterations**: 200
- **Context Window**: +/- 3 tokens

## 4. Metrics

### Dev Set
- **Macro-F1**: 1.000
- **PII Precision**: 1.000
- **PII Recall**: 1.000
- **PII F1**: 1.000
*(Note: Perfect scores on dev set suggest it may be too small or similar to training data)*

### Stress Set (Robustness Test)
- **Macro-F1**: 0.580
- **PII Precision**: 0.559
- **PII Recall**: 0.570
- **PII F1**: 0.564

**Entity Breakdown (Stress Set):**
- **CREDIT_CARD**: F1 = 0.975 (Strong performance)
- **DATE**: F1 = 1.000 (Perfect)
- **PERSON_NAME**: F1 = 0.773 (Good)
- **CITY**: F1 = 0.708 (Good)
- **EMAIL**: F1 = 0.000 (Struggled with "dot/at" spoken formats in stress set)
- **PHONE**: F1 = 0.026 (Struggled with complex spoken digit patterns)

## 5. Latency
- **p50**: 0.12 ms
- **p95**: 0.28 ms
- **Target**: < 20 ms
- **Result**: Well within the latency budget (approx 70x faster than target).

## 6. Trade-offs
- **Speed vs Accuracy**: The CRF model is extremely fast (sub-millisecond latency) compared to Transformer models. However, it lacks the semantic understanding of BERT-based models, leading to lower recall on complex, unseen patterns (like the adversarial examples in the stress set).
- **Rule-based Features**: Heavily relied on handcrafted features to compensate for the lack of deep learning embeddings. This works well for structured PII (Credit Cards) but less well for variable context.
