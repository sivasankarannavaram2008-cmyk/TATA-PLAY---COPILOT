"""Part D (Task 4): Chunking, ChromaDB cosine retrieval, keyword baseline, threshold calibration, and RAG eval."""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

sys.path.insert(0, os.getcwd())
import llm_client
import mock_llm


POLICIES_DIR = os.path.join("data", "policies")
EVAL_PATH = os.path.join("data", "raw", "policy_eval.csv")
OUT_RAG_EVAL = os.path.join("outputs", "rag_eval.csv")
OUT_METRICS = os.path.join("outputs", "part_d_metrics.json")
OUT_README_D = os.path.join("outputs", "readme_d.md")

EMBEDDER_NAME = "SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')"
FALLBACK_ANSWER = "I don't have enough information to answer that."
RAG_SECTION_HEADER = "### 4. Retrieval-Augmented Policy Assistant (`chromadb` + `all-MiniLM-L6-v2`)"


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping chunks starting at 0, size-overlap, ... while start + overlap < len(text)."""
    chunks = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def load_policy_texts(policies_dir: str = POLICIES_DIR) -> dict[str, str]:
    """Load all policy text files sorted by filename."""
    docs = {}
    for path in sorted(glob.glob(os.path.join(policies_dir, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            docs[fname] = f.read().strip()
    return docs


def build_policy_collection(
    policies_dir: str = POLICIES_DIR,
    size: int = 400,
    overlap: int = 60,
    collection_name: str = "policies_400_60",
    client: chromadb.ClientAPI | None = None,
) -> tuple[chromadb.Collection, dict[str, int]]:
    """Chunk policy files, embed with all-MiniLM-L6-v2, and store in an in-memory cosine Chroma collection."""
    if client is None:
        client = chromadb.Client()
    existing_names = [c.name for c in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(collection_name)

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    docs = load_policy_texts(policies_dir)
    ids, texts, metas = [], [], []
    counts_per_file = {}
    for fname, content in docs.items():
        chunks = chunk_text(content, size=size, overlap=overlap)
        counts_per_file[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}::chunk_{idx}")
            texts.append(ch)
            metas.append({"source": fname, "chunk": idx})

    collection.add(ids=ids, documents=texts, metadatas=metas)
    return collection, counts_per_file


def retrieve(collection: chromadb.Collection, query: str, k: int = 3) -> list[dict]:
    """Retrieve top-k chunks from Chroma returning source, cosine similarity (1 - distance), and text."""
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    return [
        {
            "source": str(meta["source"]),
            "similarity": float(1.0 - dist),
            "text": str(doc),
        }
        for doc, meta, dist in zip(docs, metas, dists)
    ]


def keyword_baseline(question: str, docs: dict[str, str]) -> str:
    """Pick policy file with highest non-stopword overlap, breaking ties alphabetically."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = None
    best_score = -1
    for fname in sorted(docs):
        f_words = set(re.findall(r"[a-z]+", docs[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & f_words)
        if overlap > best_score:
            best_score = overlap
            best_file = fname
    return best_file or ""


def _norm_ws(text: str) -> str:
    """Collapse whitespace and lowercase text for robust fact-substring checks."""
    return " ".join((text or "").lower().split())


def answer(
    collection: chromadb.Collection,
    question: str,
    threshold: float,
    grounded: bool = True,
) -> tuple[str, list[str]]:
    """Answer a policy question via RAG with threshold rejection (when grounded) or ungrounded prompt."""
    chunks = retrieve(collection, question, k=3)
    sources = [c["source"] for c in chunks]

    if grounded and chunks[0]["similarity"] < threshold:
        return FALLBACK_ANSWER, []

    ctx_block = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)
    user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{question}"
    if grounded:
        sys_msg = (
            "POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information."
        )
    else:
        sys_msg = "POLICY ASSISTANT. Answer the question."

    reply = llm_client.call_llm(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
    )
    return reply, sources


def run_rag_eval() -> dict:
    """Run full Task 4 retrieval, calibration, grounded/ungrounded QA, and chunk-size experiment."""
    docs = load_policy_texts(POLICIES_DIR)
    eval_df = pd.read_csv(EVAL_PATH, keep_default_na=False)
    chroma_client = chromadb.Client()

    # (a)-(b) Chunk size 400 / overlap 60
    col_400, counts_400 = build_policy_collection(
        POLICIES_DIR, size=400, overlap=60, collection_name="policies_400_60", client=chroma_client
    )

    retrieval_rows = []
    kw_correct = 0
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        exp_fact = row["expected_fact"]
        chunks = retrieve(col_400, q, k=3)
        top1_src = chunks[0]["source"]
        top1_sim = chunks[0]["similarity"]
        hit3 = (exp_file in [c["source"] for c in chunks]) if exp_file else False
        hit1 = (top1_src == exp_file) if exp_file else False

        kw_pred = keyword_baseline(q, docs)
        if exp_file and kw_pred == exp_file:
            kw_correct += 1

        fact_in_top3 = (
            _norm_ws(exp_fact) in _norm_ws(" ".join(c["text"] for c in chunks))
            if exp_fact
            else False
        )
        retrieval_rows.append(
            {
                "question": q,
                "expected_file": exp_file,
                "expected_fact": exp_fact,
                "top1_source": top1_src,
                "top1_similarity": top1_sim,
                "hit_at_3": bool(hit3),
                "hit_at_1": bool(hit1),
                "kw_pred": kw_pred,
                "fact_in_top3": bool(fact_in_top3),
            }
        )

    ans_rows = [r for r in retrieval_rows if r["expected_file"] != ""]
    unans_rows = [r for r in retrieval_rows if r["expected_file"] == ""]

    ans_sims = [r["top1_similarity"] for r in ans_rows]
    unans_sims = [r["top1_similarity"] for r in unans_rows]
    min_ans_sim = min(ans_sims)
    max_ans_sim = max(ans_sims)
    max_unans_sim = max(unans_sims)
    threshold = (min_ans_sim + max_unans_sim) / 2.0
    window_width = min_ans_sim - max_unans_sim

    # (d) Grounded vs Ungrounded runs
    mock_llm.reset()
    llm_client.reset_stats()
    grounded_answers = [answer(col_400, r["question"], threshold=threshold, grounded=True)[0] for r in retrieval_rows]

    mock_llm.reset()
    llm_client.reset_stats()
    ungrounded_answers = [answer(col_400, r["question"], threshold=threshold, grounded=False)[0] for r in retrieval_rows]

    rag_eval_df = pd.DataFrame(
        {
            "question": [r["question"] for r in retrieval_rows],
            "expected_file": [r["expected_file"] for r in retrieval_rows],
            "top1_source": [r["top1_source"] for r in retrieval_rows],
            "top1_similarity": [round(r["top1_similarity"], 6) for r in retrieval_rows],
            "hit_at_3": [r["hit_at_3"] for r in retrieval_rows],
            "grounded_answer": grounded_answers,
            "ungrounded_answer": ungrounded_answers,
        }
    )
    os.makedirs(os.path.dirname(OUT_RAG_EVAL), exist_ok=True)
    rag_eval_df.to_csv(OUT_RAG_EVAL, index=False)

    grounded_fact_hits = sum(
        1
        for r, ga in zip(retrieval_rows, grounded_answers)
        if r["expected_fact"] and _norm_ws(r["expected_fact"]) in _norm_ws(ga)
    )
    unans_fallback_hits = sum(
        1
        for r, ga in zip(retrieval_rows, grounded_answers)
        if r["expected_file"] == "" and ga == FALLBACK_ANSWER
    )
    distinct_ungrounded = len(set(ungrounded_answers))

    # (e) Chunk size 200 / overlap 30 on the 12 answerable questions
    col_200, counts_200 = build_policy_collection(
        POLICIES_DIR, size=200, overlap=30, collection_name="policies_200_30", client=chroma_client
    )
    mock_llm.reset()
    llm_client.reset_stats()
    top3_fact_200 = 0
    ans_fact_200 = 0
    for r in ans_rows:
        chunks200 = retrieve(col_200, r["question"], k=3)
        if _norm_ws(r["expected_fact"]) in _norm_ws(" ".join(c["text"] for c in chunks200)):
            top3_fact_200 += 1
        ga200, _ = answer(col_200, r["question"], threshold=threshold, grounded=True)
        if _norm_ws(r["expected_fact"]) in _norm_ws(ga200):
            ans_fact_200 += 1

    return {
        "embedder": EMBEDDER_NAME,
        "chunks_400_60": {
            "total": int(sum(counts_400.values())),
            "per_file": counts_400,
        },
        "retrieval_400_60": {
            "answerable_top3_hits": sum(1 for r in ans_rows if r["hit_at_3"]),
            "answerable_top1_hits": sum(1 for r in ans_rows if r["hit_at_1"]),
            "answerable_top1_min": float(min_ans_sim),
            "answerable_top1_max": float(max_ans_sim),
            "answerable_top1_mean": float(sum(ans_sims) / len(ans_sims)),
            "unanswerable_top1_sims": [float(s) for s in unans_sims],
            "unanswerable_questions": [r["question"] for r in unans_rows],
            "keyword_baseline_correct": int(kw_correct),
            "top3_fact_hits": sum(1 for r in ans_rows if r["fact_in_top3"]),
        },
        "calibration": {
            "threshold": float(threshold),
            "window_width": float(window_width),
            "grounded_fact_hits": int(grounded_fact_hits),
            "unanswerable_fallback_hits": int(unans_fallback_hits),
            "distinct_ungrounded_answers": int(distinct_ungrounded),
            "ungrounded_sample_answer": ungrounded_answers[0],
        },
        "chunks_200_30": {
            "total": int(sum(counts_200.values())),
            "per_file": counts_200,
            "top3_fact_hits": int(top3_fact_200),
            "grounded_fact_hits": int(ans_fact_200),
        },
        "per_question": [
            {
                "question": r["question"],
                "expected_file": r["expected_file"],
                "top1_source": r["top1_source"],
                "top1_similarity": r["top1_similarity"],
                "hit_at_3": r["hit_at_3"],
                "kw_pred": r["kw_pred"],
                "grounded_fact_ok": bool(_norm_ws(r["expected_fact"]) in _norm_ws(ga)) if r["expected_fact"] else (ga == FALLBACK_ANSWER),
            }
            for r, ga in zip(retrieval_rows, grounded_answers)
        ],
    }


def update_outputs(res: dict) -> None:
    """Update outputs/part_d_metrics.json and outputs/readme_d.md with Task 4 RAG evaluation tables."""
    os.makedirs("outputs", exist_ok=True)
    metrics = {}
    if os.path.exists(OUT_METRICS):
        with open(OUT_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    metrics["task4_rag"] = res
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    existing = ""
    if os.path.exists(OUT_README_D):
        with open(OUT_README_D, "r", encoding="utf-8") as f:
            existing = f.read()
        if RAG_SECTION_HEADER in existing:
            existing = existing.split(RAG_SECTION_HEADER)[0].rstrip() + "\n\n"
        elif existing and not existing.endswith("\n\n"):
            existing = existing.rstrip() + "\n\n"

    c400 = res["chunks_400_60"]
    ret = res["retrieval_400_60"]
    cal = res["calibration"]
    c200 = res["chunks_200_30"]

    lines = [
        RAG_SECTION_HEADER,
        "",
        f"- **Embedder & vector store:** In-memory `chromadb.Client()` with explicit `hnsw:space = cosine` (`similarity = 1 - distance`) and `{res['embedder']}`.",
        "",
        "#### (a) Policy Chunk Counts (`size=400, overlap=60`)",
        "",
        "| Policy File | Chunks |",
        "|---|---:|",
    ]
    for fname, cnt in c400["per_file"].items():
        lines.append(f"| `{fname}` | {cnt} |")
    lines.append(f"| **Total** | **{c400['total']}** |")

    lines.extend(
        [
            "",
            "#### (c)-(d) Retrieval, Keyword Baseline & Grounded QA (`400/60`)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Answerable top-3 file hits | {ret['answerable_top3_hits']} / 12 |",
            f"| Answerable top-1 file hits | {ret['answerable_top1_hits']} / 12 |",
            f"| Answerable top-1 similarity range | {ret['answerable_top1_min']:.3f} to {ret['answerable_top1_max']:.3f} (mean {ret['answerable_top1_mean']:.3f}) |",
            f"| Unanswerable top-1 similarities | {', '.join(f'{s:.3f}' for s in ret['unanswerable_top1_sims'])} |",
            f"| Keyword baseline top-1 accuracy | {ret['keyword_baseline_correct']} / 12 |",
            f"| Computed midpoint threshold | {cal['threshold']:.4f} (margin / window width: {cal['window_width']:.4f}) |",
            f"| Grounded answers containing expected fact | {cal['grounded_fact_hits']} / 12 |",
            f"| Unanswerable questions returning exact fallback | {cal['unanswerable_fallback_hits']} / 4 |",
            f"| Distinct ungrounded answers across 16 questions | {cal['distinct_ungrounded_answers']} (\"{cal['ungrounded_sample_answer']}\") |",
            "",
            "#### (e) Chunk-Size Comparison (`400/60` vs `200/30` on 12 Answerable Questions)",
            "",
            "| Chunk Config | Total Chunks | Expected Fact in Top-3 Chunks | Grounded Answer Contains Fact |",
            "|---|---:|---:|---:|",
            f"| `size=400, overlap=60` | {c400['total']} | {ret['top3_fact_hits']} / 12 | {cal['grounded_fact_hits']} / 12 |",
            f"| `size=200, overlap=30` | {c200['total']} | {c200['top3_fact_hits']} / 12 | {c200['grounded_fact_hits']} / 12 |",
            "",
        ]
    )

    with open(OUT_README_D, "w", encoding="utf-8") as f:
        f.write(existing + "\n".join(lines))


def print_stage3_report_and_checks(res: dict) -> None:
    """Print Stage 3 retrieval/RAG metrics and CHECK table against brief references."""
    c400 = res["chunks_400_60"]
    ret = res["retrieval_400_60"]
    cal = res["calibration"]
    c200 = res["chunks_200_30"]

    print("=== Task 4: RAG Evaluation ===")
    print(f"Embedder: {res['embedder']}")
    print(f"Chunks (400/60): total={c400['total']} -> {c400['per_file']}")
    print(f"Top-3 hits: {ret['answerable_top3_hits']}/12 | Top-1 hits: {ret['answerable_top1_hits']}/12")
    print(f"Answerable top-1 sim range: {ret['answerable_top1_min']:.3f} .. {ret['answerable_top1_max']:.3f} (mean {ret['answerable_top1_mean']:.3f})")
    print(f"Unanswerable top-1 sims: {[round(x, 3) for x in ret['unanswerable_top1_sims']]}")
    for q, s in zip(ret["unanswerable_questions"], ret["unanswerable_top1_sims"]):
        print(f"  Unans ({s:.3f}): {q}")
    print(f"Keyword baseline top-1: {ret['keyword_baseline_correct']}/12")
    print(f"Calibrated threshold: {cal['threshold']:.4f} (window width: {cal['window_width']:.4f})")
    print(f"Grounded fact hits: {cal['grounded_fact_hits']}/12 | Unans fallback: {cal['unanswerable_fallback_hits']}/4 | Distinct ungrounded: {cal['distinct_ungrounded_answers']}")
    print(f"Chunks (200/30): total={c200['total']} | top3_fact={c200['top3_fact_hits']}/12 | grounded_fact={c200['grounded_fact_hits']}/12")

    ref_counts = {
        "cancellation_policy.txt": 2,
        "plan_change_policy.txt": 3,
        "recharge_and_refund_policy.txt": 3,
        "retention_offers_policy.txt": 3,
        "technical_support_policy.txt": 2,
    }
    ref_unans = [0.069, -0.047, 0.295, 0.304]
    unans_ok = all(abs(a - b) <= 0.05 for a, b in zip(ret["unanswerable_top1_sims"], ref_unans))

    checks = [
        ("chunks_400_total", c400["total"], 13, c400["total"] == 13),
        ("chunks_400_per_file", c400["per_file"] == ref_counts, True, c400["per_file"] == ref_counts),
        ("top3_file_hits", ret["answerable_top3_hits"], 12, ret["answerable_top3_hits"] == 12),
        ("top1_file_hits", ret["answerable_top1_hits"], 12, ret["answerable_top1_hits"] == 12),
        ("ans_sim_range", (round(ret["answerable_top1_min"], 3), round(ret["answerable_top1_max"], 3)), "(0.334, 0.637) (+/-0.05)", abs(ret["answerable_top1_min"] - 0.334) <= 0.05 and abs(ret["answerable_top1_max"] - 0.637) <= 0.05),
        ("unans_sims", [round(x, 3) for x in ret["unanswerable_top1_sims"]], "[0.069, -0.047, 0.295, 0.304] (+/-0.05)", unans_ok),
        ("keyword_baseline", ret["keyword_baseline_correct"], "9 (+/-1)", abs(ret["keyword_baseline_correct"] - 9) <= 1),
        ("threshold_midpoint", round(cal["threshold"], 3), "~0.32 (+/-0.05)", abs(cal["threshold"] - 0.32) <= 0.05),
        ("grounded_fact_hits", cal["grounded_fact_hits"], 12, cal["grounded_fact_hits"] == 12),
        ("unans_fallback_hits", cal["unanswerable_fallback_hits"], 4, cal["unanswerable_fallback_hits"] == 4),
        ("ungrounded_same_answer", cal["distinct_ungrounded_answers"], 1, cal["distinct_ungrounded_answers"] == 1),
        ("chunks_200_total", c200["total"], 25, c200["total"] == 25),
        ("chunks_200_top3_facts", c200["top3_fact_hits"], 11, c200["top3_fact_hits"] == 11),
        ("chunks_200_grounded_facts", c200["grounded_fact_hits"], 8, c200["grounded_fact_hits"] == 8),
    ]

    print("\nCHECK TABLE (Part D — Stage 3)")
    print(f"{'Check':<26} | {'My Value':<32} | {'Reference':<36} | {'Status'}")
    print("-" * 104)
    fails = 0
    for name, val, ref, ok in checks:
        if not ok:
            fails += 1
        print(f"{name:<26} | {str(val):<32} | {str(ref):<36} | {'PASS' if ok else 'FAIL'}")
    print(f"\nStage 3 Summary: {len(checks) - fails}/{len(checks)} checks PASSED.")


def main() -> None:
    """Run Task 4 RAG evaluation and update outputs/rag_eval.csv, metrics JSON, and readme_d.md."""
    res = run_rag_eval()
    update_outputs(res)
    print_stage3_report_and_checks(res)


if __name__ == "__main__":
    main()
