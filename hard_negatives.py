"""Hard negative mining: the fine-tuned model's own mistakes, as new training pairs.

For every Abt product that has a match in the TRAIN pairs, search the Buy catalog with the fine-tuned
embedding and keep the most similar products that are not its match: "similar but different" pairs the
model itself confuses. They are added to the training data with label 0 (finetune.py, NEGATIVES=hard).

Why this is safe:
- Abt-Buy is almost one-to-one (611 Abt products with a train match, 5 of them with two), so once the
  match of a product is known, the other catalog products are not its match.
- Only products with a TRAIN match are mined, and any pair that appears in train, valid or test is
  skipped, so no valid/test pair is relabelled or used. Valid and test labels are never read.

    python hard_negatives.py        -> data/hard_negatives.csv
"""
import pandas as pd

from data import DATA, load_catalogs, load_pairs
from matchers import EmbeddingMatcher

MODEL_DIR = "models/minilm-abtbuy"
PER_PRODUCT = 3          # hard negatives per Abt product
SEARCH_DEPTH = 10        # look at this many nearest Buy products
OUT = DATA + "hard_negatives.csv"


def mine(left_ids, left_names, right_ids, similarity, matches, forbidden, per_product, depth):
    """For each left product, the most similar right products that are not its match and not a known pair.
    `similarity` is a (left x right) matrix; returns rows of (ltable_id, rtable_id, similarity, rank)."""
    rows = []
    for i, l in enumerate(left_ids):
        order = similarity[i].argsort()[::-1][:depth]
        kept = 0
        for rank, j in enumerate(order, start=1):
            r = right_ids[j]
            if r in matches.get(l, set()) or (l, r) in forbidden:
                continue
            rows.append((l, r, float(similarity[i, j]), rank))
            kept += 1
            if kept == per_product:
                break
    return rows


if __name__ == "__main__":
    table_a, table_b = load_catalogs()
    train = load_pairs("train", table_a, table_b)
    positives = train[train["label"] == 1]
    matches = positives.groupby("ltable_id")["rtable_id"].apply(set).to_dict()

    forbidden = set()                    # every pair that already has a label somewhere (labels not used)
    for split in ["train", "valid", "test"]:
        pairs = pd.read_csv(DATA + split + ".csv")
        forbidden |= set(zip(pairs["ltable_id"], pairs["rtable_id"]))

    left = table_a[table_a["id"].isin(matches)].reset_index(drop=True)
    model = EmbeddingMatcher(MODEL_DIR).model
    left_vectors = model.encode(list(left["name"]), normalize_embeddings=True, batch_size=64)
    right_vectors = model.encode(list(table_b["name"]), normalize_embeddings=True, batch_size=64)
    similarity = left_vectors @ right_vectors.T

    rows = mine(list(left["id"]), list(left["name"]), list(table_b["id"]), similarity, matches, forbidden,
                PER_PRODUCT, SEARCH_DEPTH)
    mined = pd.DataFrame(rows, columns=["ltable_id", "rtable_id", "similarity", "rank"])
    mined["label"] = 0
    mined.to_csv(OUT, index=False)

    # How often was the model's top-1 already a wrong product? That is what mining targets.
    top1_wrong = sum(table_b["id"][similarity[i].argmax()] not in matches[l] for i, l in enumerate(left["id"]))
    print(f"{len(left)} Abt products with a train match; the model's nearest Buy product is wrong for {top1_wrong}")
    print(f"mined {len(mined)} hard negatives (mean similarity {mined['similarity'].mean():.3f}) -> {OUT}")
    names_a = table_a.set_index("id")["name"]
    names_b = table_b.set_index("id")["name"]
    for _, row in mined.sort_values("similarity", ascending=False).head(8).iterrows():
        print(f"  {row['similarity']:.3f}  {names_a[row['ltable_id']]}  ||  {names_b[row['rtable_id']]}")
