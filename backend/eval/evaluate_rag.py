"""Evaluate the RAG pipeline on backend/eval/rag_eval_set.json.

Retrieval metrics (answerable questions, no LLM needed)
  Hit@k   share of questions with at least one relevant chunk in the top k
  MRR     mean of 1/rank of the first relevant chunk (0 if none in the top 10)
Generation metrics (one RAG answer per question)
  Answer correctness   all key facts of the question appear in the answer
  Faithfulness         share of the answer's claims supported by the retrieved excerpts, judged by a
                       separate LLM (LLM-as-judge) that only sees the excerpts and the answer
  Citation precision   share of cited excerpts that come from the gold page
  Refusal accuracy     unanswerable questions refused / answerable questions not refused

Usage (from the backend folder):
    python -m eval.evaluate_rag --retrieval          # retrieval grid: 3 chunk sizes x top-k
    python -m eval.evaluate_rag --generation         # answers + judge for the configured runs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from haystack.dataclasses import ChatMessage  # noqa: E402
from haystack_integrations.components.generators.google_genai import GoogleGenAIChatGenerator  # noqa: E402
from haystack_integrations.components.retrievers.mongodb_atlas import MongoDBAtlasEmbeddingRetriever  # noqa: E402

from app.config import collection_name, settings  # noqa: E402
from app.rag.embedding import query_embedder  # noqa: E402
from app.rag.pipeline import GENERATION_OPTIONS, RAGService  # noqa: E402
from app.rag.store import get_document_store  # noqa: E402

EVAL_DIR = BACKEND / "eval"
RESULTS_DIR = EVAL_DIR / "results"
QUERY_CACHE = BACKEND / "outputs" / "query_embedding_cache.json"
CHUNK_CONFIGS = [(200, 30), (350, 50), (500, 75)]
GENERATION_RUNS = [(200, 30, 5), (350, 50, 3), (350, 50, 5), (350, 50, 8), (500, 75, 5)]
JUDGE_MODEL = "gemini-3.8-flash"  # a different model from the answer model; its own daily quota


def with_retry(fn, *args, tries: int = 6, **kwargs):
    """Call fn, waiting and retrying on rate limits (429) or overloaded servers (503)."""
    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            if attempt == tries - 1 or not re.search(r"429|503|RESOURCE_EXHAUSTED|UNAVAILABLE", msg):
                raise
            delay = re.search(r"retry in ([\d.]+)s", msg)
            wait = min(float(delay.group(1)) + 2, 120) if delay else 30
            print(f"    rate limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)


class CachedQueryEmbedder:
    """Embeds each question once and reuses it for every configuration (saves API quota)."""
    def __init__(self):
        self.cache = json.loads(QUERY_CACHE.read_text()) if QUERY_CACHE.exists() else {}
        self.embedder = query_embedder()

    def run(self, text: str):
        if text not in self.cache:
            self.cache[text] = with_retry(self.embedder.run, text=text)["embedding"]
            QUERY_CACHE.parent.mkdir(parents=True, exist_ok=True)
            QUERY_CACHE.write_text(json.dumps(self.cache))
        return {"embedding": self.cache[text]}


def load_questions() -> list[dict]:
    return json.loads((EVAL_DIR / "rag_eval_set.json").read_text(encoding="utf-8"))["questions"]


def is_relevant(source, question: dict) -> bool:
    content = source.content.lower()
    file = source.url.rstrip("/").split("/doc/")[-1].replace("/", "__") + ".md"
    return any(file == g["file"] and g["phrase"].lower() in content for g in question["gold"])


def make_service(words: int, overlap: int, top_k: int, embedder: CachedQueryEmbedder) -> RAGService:
    store = get_document_store(collection_name(words, overlap))
    generator = GoogleGenAIChatGenerator(model=settings.chat_model, generation_kwargs=dict(GENERATION_OPTIONS))
    return RAGService(embedder, MongoDBAtlasEmbeddingRetriever(document_store=store), generator, top_k=top_k)


# ---------------------------------------------------------------- retrieval
def evaluate_retrieval(questions, embedder) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    results = {}
    for words, overlap in CHUNK_CONFIGS:
        service = make_service(words, overlap, 10, embedder)
        ranks, per_question = [], {}
        for q in answerable:
            sources = service.retrieve(q["question"], top_k=10)
            rank = next((s.number for s in sources if is_relevant(s, q)), None)
            ranks.append(rank)
            per_question[q["id"]] = {"first_relevant_rank": rank, "top_score": round(sources[0].score, 4)}
        n = len(ranks)
        metrics = {f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in (1, 3, 5, 8, 10)}
        metrics["mrr@10"] = round(sum(1 / r for r in ranks if r) / n, 3)
        # top similarity score of unanswerable questions vs answerable ones (is a score threshold useful?)
        metrics["mean_top_score_answerable"] = round(sum(v["top_score"] for v in per_question.values()) / n, 4)
        unans = [service.retrieve(q["question"], top_k=1)[0].score for q in questions if not q["answerable"]]
        metrics["mean_top_score_unanswerable"] = round(sum(unans) / len(unans), 4)
        results[f"w{words}_o{overlap}"] = {"metrics": metrics, "per_question": per_question}
        print(f"  w{words}_o{overlap}: {metrics}", flush=True)
    return results


# ---------------------------------------------------------------- generation
# Free-tier quotas are small (the judge model allows ~20 calls a day), so:
#   * every answer and every judgement is cached in GEN_CACHE, and a rerun resumes where it stopped;
#   * the judge checks all answers of one run in a single call (5 judge calls in total).
GEN_CACHE = BACKEND / "outputs" / "generation_cache_v11.json"

JUDGE_PROMPT = """You check whether answers are faithful to their source excerpts.
Below are several CASES. For each case, split the ANSWER into its individual factual claims
(ignore citation markers like [1]) and decide for each claim whether it is directly supported by
that case's EXCERPTS. Use no outside knowledge and never use excerpts from another case.
Return only JSON of the form:
{{"<case id>": {{"claims": [{{"claim": "...", "supported": true}}]}}, ...}}

{cases}"""


def gold_file(url: str) -> str:
    return url.rstrip("/").split("/doc/")[-1].replace("/", "__") + ".md"


def load_gen_cache() -> dict:
    return json.loads(GEN_CACHE.read_text(encoding="utf-8")) if GEN_CACHE.exists() else {"answers": {}, "judgements": {}}


def save_gen_cache(cache: dict) -> None:
    GEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GEN_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def generate_answers(questions, embedder, cache, words, overlap, top_k) -> list[dict]:
    name = f"w{words}_o{overlap}_k{top_k}"
    service, rows = None, []
    for q in questions:
        key = f"{name}|{q['id']}"
        if key not in cache["answers"]:
            service = service or make_service(words, overlap, top_k, embedder)
            t0 = time.time()
            result = with_retry(service.ask, q["question"])
            cache["answers"][key] = {
                "id": q["id"], "answerable": q["answerable"], "refused": result.refused,
                "answer": result.answer, "latency_s": round(time.time() - t0, 1),
                "cited": [{"title": s.title, "section": s.section, "url": s.url} for s in result.cited],
                "retrieved_relevant": any(is_relevant(s, q) for s in result.retrieved),
                "excerpts": [f"[{s.number}] {s.content}" for s in result.retrieved],
            }
            save_gen_cache(cache)
            print(f"    {name} {q['id']} refused={result.refused}", flush=True)
        rows.append(cache["answers"][key])
    return rows


def judge_run(judge, cache, name: str, rows: list[dict]) -> dict:
    if name not in cache["judgements"]:
        to_judge = [r for r in rows if r["answerable"] and not r["refused"]]
        cases = "\n\n".join(f"### CASE {r['id']}\nEXCERPTS:\n" + "\n\n".join(r["excerpts"])
                             + f"\n\nANSWER:\n{r['answer']}" for r in to_judge)
        print(f"    judging {name} ({len(to_judge)} answers in one call)", flush=True)
        reply = with_retry(judge.run, messages=[ChatMessage.from_user(JUDGE_PROMPT.format(cases=cases))])
        text = reply["replies"][0].text or ""
        cache["judgements"][name] = json.loads(text[text.index("{"): text.rindex("}") + 1])
        save_gen_cache(cache)
    return cache["judgements"][name]


def score_run(questions, rows, judgement) -> dict:
    by_id = {q["id"]: q for q in questions}
    judgement = {k.replace("CASE", "").strip(): v for k, v in judgement.items()}  # judge may echo "CASE Q01"
    out_rows = []
    for r in rows:
        q, row = by_id[r["id"]], {k: v for k, v in r.items() if k != "excerpts"}
        if r["answerable"] and not r["refused"]:
            row["correct"] = all(f.lower() in r["answer"].lower() for f in q["key_facts"])
            gold = {g["file"] for g in q["gold"]}
            row["citation_precision"] = (round(sum(gold_file(c["url"]) in gold for c in r["cited"]) / len(r["cited"]), 3)
                                         if r["cited"] else 0.0)
            claims = (judgement.get(r["id"]) or {}).get("claims", [])
            supported = sum(1 for c in claims if c.get("supported"))
            row.update({"n_claims": len(claims), "n_supported": supported,
                        "faithfulness": round(supported / len(claims), 3) if claims else None,
                        "unsupported": [c.get("claim") for c in claims if not c.get("supported")]})
        out_rows.append(row)
    answered = [r for r in out_rows if r["answerable"] and not r["refused"]]
    n_ans = sum(1 for r in out_rows if r["answerable"])
    n_unans = len(out_rows) - n_ans
    faith = [r["faithfulness"] for r in answered if r.get("faithfulness") is not None]
    metrics = {
        "answer_correctness": round(sum(r["correct"] for r in answered) / n_ans, 3),
        "faithfulness": round(sum(faith) / len(faith), 3) if faith else None,
        "fully_faithful_answers": round(sum(1 for f in faith if f == 1.0) / len(faith), 3) if faith else None,
        "citation_precision": round(sum(r["citation_precision"] for r in answered) / len(answered), 3) if answered else None,
        "answers_with_citations": round(sum(1 for r in answered if r["cited"]) / len(answered), 3) if answered else None,
        "correct_refusals": f"{sum(1 for r in out_rows if not r['answerable'] and r['refused'])}/{n_unans}",
        "false_refusals": f"{sum(1 for r in out_rows if r['answerable'] and r['refused'])}/{n_ans}",
        "mean_latency_s": round(sum(r["latency_s"] for r in out_rows) / len(out_rows), 1),
    }
    return {"metrics": metrics, "rows": out_rows}


def evaluate_generation(questions, embedder, runs=GENERATION_RUNS) -> dict:
    cache = load_gen_cache()
    judge = GoogleGenAIChatGenerator(model=JUDGE_MODEL, generation_kwargs={"temperature": 0.0})
    results = {}
    for words, overlap, top_k in runs:
        name = f"w{words}_o{overlap}_k{top_k}"
        rows = generate_answers(questions, embedder, cache, words, overlap, top_k)
        results[name] = score_run(questions, rows, judge_run(judge, cache, name, rows))
        print(f"  {name}: {results[name]['metrics']}", flush=True)
    return results


def main() -> None:
    global GEN_CACHE
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--generation", action="store_true")
    parser.add_argument("--release", action="store_true", help="Evaluate the deployed configuration only")
    args = parser.parse_args()
    questions, embedder = load_questions(), CachedQueryEmbedder()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    meta = {"chat_model": settings.chat_model, "judge_model": JUDGE_MODEL, "embed_model": settings.embed_model,
            "embed_dim": settings.embed_dim, "n_questions": len(questions)}
    if args.retrieval:
        out = {"meta": meta, "retrieval": evaluate_retrieval(questions, embedder)}
        (RESULTS_DIR / "retrieval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.generation or args.release:
        runs = GENERATION_RUNS
        filename = "generation.json"
        if args.release:
            GEN_CACHE = BACKEND / "outputs" / "generation_cache_v122.json"
            runs = [(settings.chunk_words, settings.chunk_overlap, settings.top_k)]
            filename = "generation_1.2.2.json"
        out = {"meta": meta, "generation": evaluate_generation(questions, embedder, runs)}
        (RESULTS_DIR / filename).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done {stamp}")


if __name__ == "__main__":
    main()
