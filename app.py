"""Product Matching API: is this the same product?"""
import json

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from data import load_catalogs
from codes import codes, conflict_any
from matchers import CodeRuleMatcher, EmbeddingMatcher, HybridMatcher, TfidfMatcher
from search import CatalogSearch, embedding_vectors, hybrid_vectors, tfidf_vectors

CONFIG_PATH = "models/hybrid_config.json"   # written by tune_weight.py

app = FastAPI(title="Product Matching API")

# Built once, when the server starts.
with open(CONFIG_PATH) as f:
    config = json.load(f)
THRESHOLD = config["threshold"]

CODE_RULE = config.get("code_rule", False)
SEARCH = config.get("search", {"weight": config["weight"], "code_rule": False})

table_a, table_b = load_catalogs()
hybrid = HybridMatcher(TfidfMatcher(), EmbeddingMatcher(config["model_dir"]), weight=config["weight"])
matcher = CodeRuleMatcher(hybrid) if CODE_RULE else hybrid
matcher.fit(list(table_a["name"]) + list(table_b["name"]))   # TF-IDF needs its vocabulary

# FAISS index over the Buy catalog: same two models, with the weight chosen for search on valid.
catalog = CatalogSearch(
    hybrid_vectors(tfidf_vectors(hybrid.first.vectorizer), embedding_vectors(hybrid.second.model), SEARCH["weight"]),
    table_b["name"], code_rule=SEARCH["code_rule"],
)


class MatchRequest(BaseModel):
    left: str    # product title from store A
    right: str   # product title from store B


class MatchResponse(BaseModel):
    score: float           # similarity between 0 and 1 (0 when the model codes conflict)
    same_product: bool     # score > THRESHOLD
    code_conflict: bool    # the titles carry model codes that cannot belong to one product
    left_codes: list[str]
    right_codes: list[str]


@app.get("/", include_in_schema=False)
def root():
    """Send visitors of the bare address to the interactive docs."""
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    """Is the service up?"""
    return {"status": "ok"}


@app.post("/match", response_model=MatchResponse)
def match(request: MatchRequest):
    """Score two product titles and decide whether they are the same product."""
    score = float(matcher.score([request.left], [request.right])[0])
    return MatchResponse(score=score, same_product=score > THRESHOLD,
                         code_conflict=CODE_RULE and conflict_any(request.left, request.right),
                         left_codes=sorted(codes(request.left)), right_codes=sorted(codes(request.right)))


class SearchRequest(BaseModel):
    title: str
    k: int = Field(5, ge=1, le=20)


class SearchResult(BaseModel):
    id: int
    name: str
    score: float           # search similarity (used for the ranking)
    same_product: bool     # the /match decision for this product, code rule included


@app.post("/search", response_model=list[SearchResult])
def search(request: SearchRequest):
    """Find the k catalog products most similar to one title."""
    hits = catalog.search(request.title, request.k)
    names = [table_b["name"][row] for row, _ in hits]
    decisions = matcher.score([request.title] * len(names), names) > THRESHOLD
    return [SearchResult(id=int(table_b["id"][row]), name=name, score=score, same_product=bool(same))
            for (row, score), name, same in zip(hits, names, decisions)]
