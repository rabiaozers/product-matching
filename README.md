# Product Matching: are these two listings the same product?

Two online stores list the same product with different titles:

```
Abt:  nikon black 13.5 megapixel coolpix digital camera coolpixp6000bk
Buy:  nikon coolpix p6000 13 megapixels digital camera w / 4x wide angle
```

This project decides automatically whether two product titles describe the same product, and serves the model as a REST API (FastAPI, FAISS, Docker). It is the problem behind price comparison sites and catalog deduplication.

**Live demo:** [Streamlit app](https://rabiaozers-item-matching.streamlit.app/): compare two titles or search the catalog in the browser. The fine-tuned model is on the Hugging Face Hub: [rabiaozers/minilm-abtbuy](https://huggingface.co/rabiaozers/minilm-abtbuy).

![Demo: matching two titles, a known weakness, and catalog search](demo.gif)

## How it works

```mermaid
flowchart LR
    A[Title from store A] --> T[TF-IDF<br/>character 3-grams]
    B[Title from store B] --> T
    A --> E[Fine-tuned<br/>sentence embedding]
    B --> E
    T -->|cosine x 0.4| H[Hybrid score]
    E -->|cosine x 0.6| H
    H --> R{Model codes<br/>conflict?}
    R -->|yes| N[Different]
    R -->|no| D{score > threshold?}
    D -->|yes| S[Same product]
    D -->|no| N
```

The model-code rule is deterministic: `codes.py` pulls the model codes out of both titles (tokens with a digit, at least 4 characters, `-` `/` `.` removed, units such as `13.5`, `4gb` or `1080p` skipped). If **both** titles have codes and no pair of them matches (equal, or one contained in the other: `p6000` and `coolpixp6000bk`), the pair is "different", whatever the score.

A similar hybrid score powers catalog search: each product becomes one vector `[√w · tfidf, √(1−w) · embedding]` (w = 0.6), and FAISS returns the nearest ones.

## Results (test set)

| Method | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Always "different" (lazy baseline) | – | 0.000 | 0.000 | 0.000 |
| TF-IDF, character 3-grams | 0.60 | 0.658 | 0.636 | 0.647 |
| Pretrained embedding (all-MiniLM-L6-v2) | 0.85 | 0.500 | 0.442 | 0.469 |
| Fine-tuned embedding | 0.41 | 0.632 | 0.791 | 0.703 |
| Hybrid: 0.6 · TF-IDF + 0.4 · fine-tuned | 0.53 | 0.752 | 0.738 | 0.745 |
| **Hybrid: 0.4 · TF-IDF + 0.6 · fine-tuned + model-code rule** | 0.37 | **0.871** | **0.854** | **0.863** |

The code rule removed 36 of the 62 false alarms that the same hybrid made without it (w = 0.4: 62 → 26) and, with the lower threshold it allows, also found more true matches (154 → 176).

For reference, Ditto, a strong published model, reports F1 = 0.89 on this dataset.

Thresholds and the hybrid weight are always chosen on the **validation** set; the test set is used once.

Catalog search (one title in, nearest products out, FAISS), recall@k over the 206 true matches in the test set:

| Vectors | recall@1 | recall@5 | recall@10 | recall@20 |
|---|---|---|---|---|
| Fine-tuned embedding | 0.641 | 0.772 | 0.825 | 0.874 |
| TF-IDF | 0.859 | 0.990 | 0.995 | 1.000 |
| **Hybrid (w = 0.6)** | **0.883** | 0.990 | 0.995 | 0.995 |
| Hybrid (w = 0.6) + code rule (conflicts moved to the back) | 0.913 | 0.971 | 1.000 | 1.000 |

Search uses the hybrid **without** the code rule: on validation the rule lowered recall@1 (0.917 → 0.898), so it was not chosen. On test it would have helped (0.883 → 0.913); the decision stays the one made on validation.

## Data

[Abt-Buy](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) in the [DeepMatcher](https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md) version: two catalogs (Abt 1,081 products, Buy 1,092) and labelled pairs (train 5,743, valid 1,916, test 1,916).

Only about 11% of the pairs are matches. A model that always says "different" gets 89% accuracy and finds nothing, so this project reports precision, recall and F1 instead of accuracy.

## What I did and what I learned

1. **Baseline first.** Word-level TF-IDF reached F1 0.56 on validation. Character 3-grams raised it to 0.67, because model codes are often written together (`coolpixp6000bk` vs `p6000`).
2. **A pretrained embedding lost to TF-IDF** (F1 0.469). Error analysis showed that almost all of its false alarms were products of the same brand and category that differ only in the model code (`panasonic nnsd797s` vs `nnsd767s`). The model compares meaning, not codes.
3. **Fine-tuning** the embedding model on the labelled training pairs (cosine similarity pushed towards the label, 3 epochs) fixed most of this: F1 0.703, recall 0.44 → 0.79.
4. **Hybrid.** TF-IDF sees characters, the fine-tuned model sees meaning, and they make different mistakes. A weighted average of the two scores gave the best result (F1 0.745). Any weight between 0.2 and 0.6 gave a similar validation F1, so the result is not sensitive to this choice.
5. **Leakage check.** About 90% of test products also appear in training pairs, so a fine-tuned model could memorise products. On test pairs with at least one product never seen in training (128 pairs), the fine-tuned model still beat TF-IDF, by an even larger margin (F1 0.868 vs 0.739; vs 0.634 and 0.612 on seen pairs). It learned to compare codes rather than memorising products. The unseen group is small (128 pairs) and has a much higher match rate (52% vs 8% in the seen group), so its F1 is not directly comparable to the seen group; the comparison that matters is between the two models within each group.
6. **Search revealed a new failure.** In catalog search, the fine-tuned model ranked a *coffee maker* (`delonghi dc50b`) first for a Sony home theater (`davis50b`): it focused on the code and ignored the category. The training pairs were all "similar but different" products, so it never learned to reject obviously unrelated ones. Hybrid vectors (`[√w · tfidf, √(1−w) · embedding]`, whose dot product equals the hybrid score) fixed this: recall@1 0.883.
7. **Experiment: easy negatives.** Adding one random negative pair per training pair improved the model on its own (search recall@1 0.641 → 0.680, match F1 0.703 → 0.717) but not inside the hybrid (0.883 → 0.869, within noise), because TF-IDF already supplies the category signal. The API keeps the original model.
8. **A deterministic model-code rule** (`codes.py`) for the hardest remaining error, codes that differ by one digit. Neither model compares codes character by character, so a rule does it: if both titles have model codes and none of them match, the pair is "different". The rule, the hybrid weight and the threshold were chosen together on validation (`tune_weight.py`). Test F1 0.745 → **0.863**. A stricter variant that only vetoes codes of the same family (same first 3 characters, different digits) was measured too and chosen against on validation.
9. **Experiment: hard negative mining** (`hard_negatives.py`). For every product in the **training** pairs, the fine-tuned model searched the catalog; its top-10 wrong answers became negatives (at most 3 per product, 1,833 in total; pairs that appear anywhere in train, valid or test were skipped). The model's top-1 was wrong for 112 of 611 products. Retraining with these (`NEGATIVES=hard python finetune.py`) helped embedding-only search but hurt everything the system actually uses, all on **validation**:

   | Validation | Original model | + hard negatives |
   |---|---|---|
   | Fine-tuned alone, F1 | **0.747** | 0.632 |
   | Hybrid + code rule, best weight, F1 | **0.862** | 0.856 |
   | Search, embedding only, recall@1 | 0.583 | **0.626** |
   | Search, hybrid w = 0.6, recall@1 | **0.917** | 0.883 |

   So the API keeps the original model, and the hard-negative model was never run on test. A likely reason: Abt-Buy is labelled as one-to-one, but some "wrong" search results are really the same product sold in another colour or bundle, so a few mined negatives are mislabelled. The code rule already handles most of what hard negatives were meant to fix. One training run each, so small differences (0.862 vs 0.856) are within noise.

## Known weaknesses and next steps

- The code rule only works when **both** titles have a model code; if one side has none, the pair falls back to the score.
- The rule can veto a true match when a token that looks like a code is really a quantity or size not in the unit list (`10-cup`), or when one store adds its own part number to the title.
- Some labels in the dataset look wrong (the same product in another colour labelled as a match, or not); this caps every method.
- Titles with typos and no model code on one side (`tivo ... ag0100` vs `tvio ... adpator`) are missed. Only product names are used; descriptions could help.
- Store requests and decisions in PostgreSQL (planned with `docker compose`).

## API

`POST /match`: are two titles the same product?

```bash
curl -X POST http://127.0.0.1:8000/match -H "Content-Type: application/json" \
  -d '{"left": "logitech black v220 cordless optical mouse 910000153", "right": "logitech v220 cordless optical mouse 910-000153"}'
# {"score": 0.67, "same_product": true, "code_conflict": false, "left_codes": ["910000153", "v220"], "right_codes": ["910000153", "v220"]}
```

The one-digit case that the models alone got wrong:

```bash
curl -X POST http://127.0.0.1:8000/match -H "Content-Type: application/json" \
  -d '{"left": "panasonic 1.6 cu ft stainless steel microwave nnsd797s", "right": "panasonic nn-sd767s microwave oven stainless"}'
# {"score": 0.0, "same_product": false, "code_conflict": true, "left_codes": ["nnsd797s"], "right_codes": ["nnsd767s"]}
```

`POST /search`: the k most similar catalog products for one title (k between 1 and 20).

```bash
curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"title": "sony bravia theater black micro system davis50b", "k": 3}'
# [{"id": 949, "name": "sony bravia dav-is50 / b home theater system", "score": 0.59, "same_product": true}, ...]
```

Interactive documentation: `http://127.0.0.1:8000/docs`.

`code_conflict` is true when the model-code rule vetoed the pair; `left_codes` and `right_codes` show the codes it found.

The threshold, hybrid weight, code rule, search settings and model folder are not hard-coded in the API: `tune_weight.py` chooses them on the validation set and writes `models/hybrid_config.json`, which `app.py` reads at start-up.

## How to run

The data is not stored in this repository (see step 2). The fine-tuned model is on Hugging Face: [rabiaozers/minilm-abtbuy](https://huggingface.co/rabiaozers/minilm-abtbuy).

1. Install: `pip install torch` and `pip install -r requirements.txt`
2. Download [`abt_buy_exp_data.zip`](http://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Textual/Abt-Buy/abt_buy_exp_data.zip) and put `tableA.csv`, `tableB.csv`, `train.csv`, `valid.csv`, `test.csv` in `data/deepmatcher/`.
3. Get the fine-tuned model, either
   - download it from Hugging Face: `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('rabiaozers/minilm-abtbuy').save('models/minilm-abtbuy')"`, or
   - train it yourself (about 25 minutes on a laptop CPU): `python finetune.py`
4. Choose the hybrid weight, threshold and code rule: `python tune_weight.py` (search settings: `python search.py valid`)
5. Start the API: `uvicorn app:app --reload`, or with Docker:

```bash
docker build -t product-matching .
docker run --rm -p 8000:8000 product-matching
```

Demo locally: `pip install -r streamlit_app/requirements.txt` and `streamlit run streamlit_app/app.py`. The fine-tuned model is uploaded once with `python streamlit_app/upload_model.py`.

Unit tests (no data or model needed): `python -m pytest -q`

## Files

| File | Purpose |
|---|---|
| `data.py` | Load catalogs and pairs; attach product names (pandas merge) |
| `matchers.py` | `TfidfMatcher`, `EmbeddingMatcher`, `HybridMatcher`, `CodeRuleMatcher`: same interface, `fit` and `score` |
| `codes.py` | Model-code extraction and the deterministic conflict rule |
| `evaluate.py` | Threshold on validation, precision / recall / F1 on test, comparison table |
| `finetune.py` | Fine-tune the embedding model on the training pairs (`NEGATIVES=easy` or `hard` for the experiments) |
| `hard_negatives.py` | Mine hard negatives from the model's own wrong search results, training products only |
| `tune_weight.py` | Choose the hybrid weight, threshold and code rule on validation; write the config |
| `search.py` | FAISS catalog search, hybrid vectors, recall@k |
| `app.py` | FastAPI service: `/match`, `/search`, `/health` |
| `streamlit_app/` | Live demo (Streamlit Community Cloud): same models, weight and threshold as the API; loads the model from the Hugging Face Hub |
| `explore.py`, `errors.py`, `unseen_check.py`, `compare_models.py` | Data exploration, error analysis, leakage check, model comparison |
| `tests/` | Unit tests (run by GitHub Actions on every push) |
