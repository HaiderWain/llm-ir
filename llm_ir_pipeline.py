from __future__ import annotations
import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional
import google.generativeai as genai
import csv, json
from datetime import datetime
import contextlib
import hashlib, requests, pathlib

# -----------------------------
# Utils
# -----------------------------


def set_seed(seed: int):
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def read_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: str, rows: Iterable[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def save_run_summary(summary: dict, json_path: str | None, csv_path: str | None):
    # JSON (overwrite)
    if json_path:
        _ensure_dir(json_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    # CSV (append)
    if csv_path:
        _ensure_dir(csv_path)
        row = {
            "timestamp": summary.get("timestamp"),
            "tag": summary.get("tag"),
            "corpus": summary.get("corpus"),
            "queries": summary.get("queries"),
            "qrels": summary.get("qrels"),
            "retriever": summary.get("retriever"),
            "dense_model": summary.get("dense_model"),
            "reranker": summary.get("reranker"),
            "ce_model": summary.get("ce_model"),
            "rewriter": summary.get("rewriter"),
            "gen_model": summary.get("gen_model"),
            "k": summary.get("k"),
            "seed": summary.get("seed"),
            "n_queries": summary.get("n_queries"),
            "ndcg@10": summary["metrics"].get("ndcg@10"),
            "mrr@10": summary["metrics"].get("mrr@10"),
            "recall@100": summary["metrics"].get("recall@100"),
            "P@10": summary["metrics"].get("P@10"),
            "P@20": summary["metrics"].get("P@20"),
            "elapsed_sec": summary.get("elapsed_sec"),
            "eval_qrels_only": summary.get("eval_qrels_only"),
        }
        fieldnames = list(row.keys())
        file_exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                w.writeheader()
            w.writerow(row)


# -----------------------------
# Data classes
# -----------------------------
@dataclass
class Document:
    doc_id: str
    text: str


@dataclass
class Query:
    qid: str
    text: str


# -----------------------------
# Query Rewriters
# -----------------------------
class QueryRewriter:
    def rewrite(self, query: str) -> str:
        raise NotImplementedError


class IdentityRewriter(QueryRewriter):
    def rewrite(self, query: str) -> str:
        return query


class LLMGenerator:
    """
    Provider routing by model prefix:
      - "gemini-..."        -> Google Gemini
      - "ollama:<model>"    -> Local Ollama (e.g., ollama:llama3.1:8b-instruct)
    Notes:
      * For Ollama, we auto-detect whether /api/chat exists; if not, we fall back to /api/generate.
      * We never use os.path.join for URLs (prevents Windows backslash issues).
      * Simple file-cache avoids hitting the LLM repeatedly for the same prompt.
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_new_tokens: int = 256,
        temperature: float = 0.3,
        cache_dir: str = "./.rewrite_cache",
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_api: str = "auto",  # "auto" | "chat" | "generate"
        timeout: int = 60,
    ):
        import os, pathlib

        self.model_name = model
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.cache_dir = cache_dir
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_api = ollama_api
        self.timeout = int(timeout)

        os.makedirs(cache_dir, exist_ok=True)

        if model.startswith("gemini-"):
            import google.generativeai as genai

            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("Set GEMINI_API_KEY for Gemini provider")
            genai.configure(api_key=api_key)
            self._gemini = genai.GenerativeModel(model)
            self._provider = "gemini"
        elif model.startswith("ollama:"):
            self._provider = "ollama"
            self._ollama_model = model.split(":", 1)[1]
        else:
            raise ValueError(f"Unknown/unsupported model string: {model}")

    def _cache_path(self, prompt: str) -> str:
        import hashlib, os, re

        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        # Sanitize model name for Windows filenames (no : < > " / \\ | ? *)
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", self.model_name)
        return os.path.join(self.cache_dir, f"{safe_model}_{key}.txt")

    def _ollama_post(self, path: str, payload: dict):
        import requests

        url = f"{self.ollama_base_url}{path}"
        return requests.post(url, json=payload, timeout=self.timeout)

    def generate(self, prompt: str) -> str:
        # cache first
        cpath = self._cache_path(prompt)
        try:
            import pathlib

            if pathlib.Path(cpath).exists():
                return pathlib.Path(cpath).read_text(encoding="utf-8").strip()
        except Exception:
            pass

        if self._provider == "gemini":
            # regular text generation (no images)
            resp = self._gemini.generate_content(
                prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_new_tokens,
                },
            )
            text = (resp.text or "").strip()

        elif self._provider == "ollama":
            # Try /api/chat (if available), otherwise fall back to /api/generate
            text = ""
            last_err = None

            # 1) maybe /api/chat
            if self.ollama_api in ("auto", "chat"):
                try:
                    r = self._ollama_post(
                        "/api/chat",
                        {
                            "model": self._ollama_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "stream": False,
                            "options": {
                                "temperature": self.temperature,
                                "num_predict": self.max_new_tokens,
                            },
                        },
                    )
                    if r.status_code == 404 and self.ollama_api == "auto":
                        raise RuntimeError("chat404")
                    r.raise_for_status()
                    data = r.json()
                    # newer Ollama returns {"message": {"content": "..."}}
                    msg = data.get("message") or {}
                    text = (msg.get("content") or "").strip()
                except Exception as e:
                    last_err = e
                    text = ""

            # 2) fall back to /api/generate
            if not text and self.ollama_api in ("auto", "generate"):
                r = self._ollama_post(
                    "/api/generate",
                    {
                        "model": self._ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": self.temperature,
                            "num_predict": self.max_new_tokens,
                        },
                    },
                )
                r.raise_for_status()
                data = r.json()
                text = (data.get("response") or "").strip()

            if not text:
                raise RuntimeError(f"Ollama generation failed: {last_err}")

        else:
            raise RuntimeError("Unsupported provider")

        # persist cache
        pathlib.Path(cpath).write_text(text, encoding="utf-8")
        return text


class HyDERewriter(QueryRewriter):
    """HyDE-style: generate a hypothetical answer passage, then use it as expanded query.
    Gao et al., 2022 (Precise Zero-shot Dense Retrieval without Relevance Labels)
    """

    def __init__(self, llm: LLMGenerator):
        self.llm = llm

    def rewrite(self, query: str) -> str:
        prompt = (
            "Write a concise, factual paragraph that would directly answer the following question.\n"
            f"Question: {query}\n"
            "Answer paragraph:"
        )
        hypo = self.llm.generate(prompt).strip()
        # Concatenate original query + hypothetical answer as expanded query
        return f"{query}\n{hypo}"


class Query2DocRewriter(QueryRewriter):
    """Query2Doc-style: generate a passage answering the query (few-shot optional).
    Wang et al., 2023. We keep it simple; you can add demonstrations.
    """

    def __init__(self, llm: LLMGenerator):
        self.llm = llm

    def rewrite(self, query: str) -> str:
        prompt = (
            "Write a short passage (3-5 sentences) that answers the given query.\n"
            f"Query: {query}\nPassage:"
        )
        doc = self.llm.generate(prompt).strip()
        return f"{query}\n{doc}"


# -----------------------------
# Retrievers
# -----------------------------
class Retriever:
    def index(self, corpus: List[Document]):
        raise NotImplementedError

    def search(self, query: str, k: int) -> List[Tuple[str, float]]:
        raise NotImplementedError


class BM25Retriever(Retriever):
    def __init__(self):
        from rank_bm25 import BM25Okapi

        self.BM25Okapi = BM25Okapi
        self.tokenized = []
        self.doc_ids = []
        self.bm25 = None

    def index(self, corpus: List[Document]):
        self.doc_ids = [d.doc_id for d in corpus]
        self.tokenized = [self._tokenize(d.text) for d in corpus]
        self.bm25 = self.BM25Okapi(self.tokenized)

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def search(self, query: str, k: int) -> List[Tuple[str, float]]:
        qtok = self._tokenize(query)
        scores = self.bm25.get_scores(qtok)
        ranked = sorted(zip(self.doc_ids, scores), key=lambda x: x[1], reverse=True)[:k]
        return ranked


class DenseRetriever(Retriever):
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        use_faiss=True,
        cache_dir=None,
        batch_size=128,
        device=None,
    ):
        from sentence_transformers import SentenceTransformer
        import numpy as np

        self.np = np
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.use_faiss = use_faiss
        self.doc_ids = []
        self.embs = None
        self.faiss_index = None
        # force device if provided
        self.model = SentenceTransformer(model_name, device=device)

        if use_faiss:
            try:
                import faiss

                self.faiss = faiss
            except Exception:
                self.faiss = None
                self.use_faiss = False

    def index(self, corpus: List[Document]):
        import os, json

        texts = [d.text for d in corpus]
        self.doc_ids = [d.doc_id for d in corpus]

        if (
            self.cache_dir
            and os.path.exists(f"{self.cache_dir}/embeddings.npy")
            and os.path.exists(f"{self.cache_dir}/doc_ids.json")
        ):
            self.embs = self.np.load(f"{self.cache_dir}/embeddings.npy")
            with open(f"{self.cache_dir}/doc_ids.json", "r", encoding="utf-8") as f:
                self.doc_ids = json.load(f)
        else:
            self.embs = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=self.batch_size,
            )
            if self.cache_dir:
                os.makedirs(self.cache_dir, exist_ok=True)
                self.np.save(f"{self.cache_dir}/embeddings.npy", self.embs)
                with open(f"{self.cache_dir}/doc_ids.json", "w", encoding="utf-8") as f:
                    json.dump(self.doc_ids, f)

        if self.use_faiss and self.faiss is not None:
            dim = self.embs.shape[1]
            self.faiss_index = self.faiss.IndexFlatIP(dim)
            self.faiss_index.add(self.embs)

    def search(self, query: str, k: int) -> List[Tuple[str, float]]:
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        if self.use_faiss and self.faiss_index is not None:
            scores, idx = self.faiss_index.search(q, k)
            ids = [self.doc_ids[i] for i in idx[0]]
            return list(zip(ids, scores[0].tolist()))
        else:
            # Pure numpy fallback
            sims = self.embs @ q[0]
            idx = sims.argsort()[::-1][:k]
            return [(self.doc_ids[i], float(sims[i])) for i in idx]


# -----------------------------
# Rerankers
# -----------------------------
class Reranker:
    def rerank(
        self, query: str, candidates: List[Tuple[str, str, float]], top_k: int
    ) -> List[Tuple[str, float]]:
        """candidates: list of (doc_id, text, retriever_score)"""
        raise NotImplementedError


class NoOpReranker(Reranker):
    def rerank(
        self, query: str, candidates: List[Tuple[str, str, float]], top_k: int
    ) -> List[Tuple[str, float]]:
        return [(doc_id, score) for doc_id, _, score in candidates[:top_k]]


class CrossEncoderReranker(Reranker):
    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=32,
        device=None,
        max_length=256,
        use_fp16=False,
    ):
        from sentence_transformers import CrossEncoder
        import torch

        self.torch = torch
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        if use_fp16 and (
            device == "cuda" or (device is None and torch.cuda.is_available())
        ):
            self.model.model.half()  # weights to fp16
        self.batch_size = batch_size

    def rerank(self, query, candidates, top_k):
        if not candidates:
            return []
        pairs = [(query, text) for (_, text, _) in candidates]
        scores = []
        self.model.model.eval()
        # mixed precision speeds up further on RTX 3080
        use_amp = next(self.model.model.parameters()).dtype == self.torch.float16
        autocast = self.torch.cuda.amp.autocast if use_amp else contextlib.nullcontext
        with self.torch.no_grad():
            with autocast():
                for i in range(0, len(pairs), self.batch_size):
                    chunk = pairs[i : i + self.batch_size]
                    sc = self.model.predict(chunk)
                    scores.extend(sc.tolist())
        rescored = [(doc_id, float(s)) for (doc_id, _, _), s in zip(candidates, scores)]
        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored[:top_k]


class LLMReranker(Reranker):
    """Pointwise LLM-as-judge reranker. Labels 0..3, rank by label."""

    def __init__(
        self,
        model_str: str,
        temperature: float = 0.2,
        max_new_tokens: int = 64,
        max_chars: int = 900,
    ):
        if not model_str:
            raise ValueError("--llm_rank_model is required for reranker=llm")
        self.max_chars = max_chars
        self.llm = LLMGenerator(
            model=model_str, temperature=temperature, max_new_tokens=max_new_tokens
        )

    def _score_once(self, q: str, d: str) -> float:
        d = d[: self.max_chars]
        prompt = (
            "You are a relevance judge. Rate how relevant the passage is to the query.\n"
            "Labels: 0=Not, 1=Somewhat, 2=Mostly, 3=Fully.\n\n"
            f"Query: {q}\nPassage: {d}\n\n"
            "Answer with a single digit: 0, 1, 2, or 3."
        )
        out = self.llm.generate(prompt)
        for ch in out:
            if ch in "0123":
                return float(ord(ch) - ord("0"))
        return 0.0

    def rerank(
        self, query: str, candidates: List[Tuple[str, str, float]], top_k: int
    ) -> List[Tuple[str, float]]:
        limit = min(top_k, len(candidates))
        out = []
        for doc_id, text, _ in candidates[:limit]:
            s = self._score_once(query, text)
            out.append((doc_id, s))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:limit]


class BlendCEReranker(Reranker):
    """
    CE + LLM blend: first score with CE, then rescore topK with LLM and blend:
        blended = alpha * LLM + (1-alpha) * CE_norm
    CE scores are z-normalized over the topK for stability.
    """

    def __init__(
        self,
        ce_model_name: str,
        ce_batch_size: int,
        ce_device: Optional[str],
        ce_max_length: int,
        ce_fp16: bool,
        llm_model: str,
        llm_temperature: float,
        llm_max_new_tokens: int,
        llm_max_chars: int,
        alpha: float = 0.6,
    ):
        self.ce = CrossEncoderReranker(
            ce_model_name,
            batch_size=ce_batch_size,
            device=ce_device,
            max_length=ce_max_length,
            use_fp16=ce_fp16,
        )
        self.llm = LLMReranker(
            llm_model,
            temperature=llm_temperature,
            max_new_tokens=llm_max_new_tokens,
            max_chars=llm_max_chars,
        )
        self.alpha = alpha

    def rerank(
        self, query: str, candidates: List[Tuple[str, str, float]], top_k: int
    ) -> List[Tuple[str, float]]:
        import numpy as np

        if not candidates:
            return []
        # Step 1: CE-only scores
        ce_pairs = [(query, text) for (_, text, _) in candidates[:top_k]]
        # reuse CE internals for batching
        scores = []
        self.ce.model.model.eval()
        with self.ce.torch.no_grad():
            for i in range(0, len(ce_pairs), self.ce.batch_size):
                chunk = ce_pairs[i : i + self.ce.batch_size]
                sc = self.ce.model.predict(chunk)
                scores.extend(sc.tolist())
        ce_scores = np.array(scores, dtype=float)
        if len(ce_scores) > 1:
            mu, sigma = ce_scores.mean(), ce_scores.std() or 1.0
            ce_norm = (ce_scores - mu) / sigma
        else:
            ce_norm = ce_scores

        # Step 2: LLM 0..3 labels
        llm_scores = []
        for doc_id, text, _ in candidates[:top_k]:
            llm_scores.append(self.llm._score_once(query, text))
        llm_scores = np.array(llm_scores, dtype=float)  # already bounded [0,3]

        blended = self.alpha * llm_scores + (1.0 - self.alpha) * ce_norm
        idx = np.argsort(-blended)
        ranked = []
        for i in idx:
            doc_id = candidates[i][0]
            ranked.append((doc_id, float(blended[i])))
        return ranked[:top_k]


# -----------------------------
# Evaluation
# -----------------------------
class Evaluator:
    def __init__(self, qrels: Dict[str, Dict[str, int]]):
        self.qrels = qrels  # qid -> {doc_id: rel}

    @staticmethod
    def dcg(rels: List[int]) -> float:
        return sum((rel / math.log2(idx + 2) for idx, rel in enumerate(rels)))

    def ndcg_at_k(self, ranked_doc_ids: List[str], qid: str, k: int) -> float:
        gold = self.qrels.get(qid, {})
        rels = [gold.get(doc_id, 0) for doc_id in ranked_doc_ids[:k]]
        idcg = self.dcg(sorted(gold.values(), reverse=True)[:k]) or 1.0
        return self.dcg(rels) / idcg

    def mrr_at_k(self, ranked_doc_ids: List[str], qid: str, k: int) -> float:
        gold = self.qrels.get(qid, {})
        for idx, doc_id in enumerate(ranked_doc_ids[:k]):
            if gold.get(doc_id, 0) > 0:
                return 1.0 / (idx + 1)
        return 0.0

    def recall_at_k(self, ranked_doc_ids: List[str], qid: str, k: int) -> float:
        gold = self.qrels.get(qid, {})
        if not gold:
            return 0.0
        hits = sum(1 for d in ranked_doc_ids[:k] if d in gold)
        return hits / len(gold)

    def precision_at_k(self, ranked_doc_ids, qid, k):
        gold = self.qrels.get(qid, {})
        if k == 0:
            return 0.0
        hits = sum(1 for d in ranked_doc_ids[:k] if gold.get(d, 0) > 0)
        return hits / k


# -----------------------------
# Orchestration
# -----------------------------
@dataclass
class RunConfig:
    retriever: str
    reranker: str
    rewriter: str
    k: int
    dense_model: Optional[str]
    ce_model: Optional[str]
    gen_model: Optional[str]
    ce_batch_size: int = 32
    seed: Optional[int] = None
    max_queries: int = 0
    progress: bool = False
    ce_max_length: int = 256
    ce_device: Optional[str] = None  # e.g., "cuda" to force GPU
    ce_fp16: bool = (False,)
    gen_max_new_tokens: int = 256
    gen_temperature: float = 0.3
    dense_cache_dir: Optional[str] = None
    dense_batch_size: int = 128
    dense_device: Optional[str] = None
    llm_rank_model: Optional[str] = None
    llm_rank_topk: int = 50
    llm_rank_max_chars: int = 900
    llm_rank_temperature: float = 0.2
    llm_rank_max_new_tokens: int = 64


class Pipeline:
    def __init__(self, cfg: RunConfig, corpus: List[Document]):
        # Rewriter
        if cfg.rewriter == "identity":
            self.rewriter = IdentityRewriter()
        elif cfg.rewriter == "hyde":
            self.rewriter = HyDERewriter(
                LLMGenerator(model=cfg.gen_model or "gpt_stub")
            )
        elif cfg.rewriter == "q2doc":
            self.rewriter = Query2DocRewriter(
                LLMGenerator(model=cfg.gen_model or "gpt_stub")
            )
        else:
            raise ValueError("Unknown rewriter")
        # Retriever
        if cfg.retriever == "bm25":
            self.retriever = BM25Retriever()
        elif cfg.retriever == "dense":
            self.retriever = DenseRetriever(
                model_name=cfg.dense_model or "sentence-transformers/all-MiniLM-L6-v2",
                use_faiss=True,
                cache_dir=cfg.dense_cache_dir,
                batch_size=cfg.dense_batch_size,
                device=cfg.dense_device,
            )
        else:
            raise ValueError("Unknown retriever")
        self.retriever.index(corpus)
        self.corpus_map = {d.doc_id: d.text for d in corpus}
        # Reranker
        if cfg.reranker == "none":
            self.reranker = NoOpReranker()
        elif cfg.reranker == "crossencoder":
            self.reranker = CrossEncoderReranker(
                model_name=cfg.ce_model or "cross-encoder/ms-marco-MiniLM-L-6-v2",
                batch_size=cfg.ce_batch_size,
                device=cfg.ce_device,
                max_length=cfg.ce_max_length,
                use_fp16=cfg.ce_fp16,
            )
        elif cfg.reranker == "llm":
            self.reranker = LLMReranker(
                model_str=cfg.llm_rank_model,
                temperature=cfg.llm_rank_temperature,
                max_new_tokens=cfg.llm_rank_max_new_tokens,
                max_chars=cfg.llm_rank_max_chars,
            )
        elif cfg.reranker == "ce_llm":
            self.reranker = BlendCEReranker(
                ce_model_name=cfg.ce_model or "cross-encoder/ms-marco-MiniLM-L-6-v2",
                ce_batch_size=cfg.ce_batch_size,
                ce_device=cfg.ce_device,
                ce_max_length=cfg.ce_max_length,
                ce_fp16=cfg.ce_fp16,
                llm_model=cfg.llm_rank_model,
                llm_temperature=cfg.llm_rank_temperature,
                llm_max_new_tokens=cfg.llm_rank_max_new_tokens,
                llm_max_chars=cfg.llm_rank_max_chars,
                alpha=cfg.blend_alpha,
            )
        else:
            raise ValueError("Unknown reranker")
        self.cfg = cfg

    def run_query(self, q: Query) -> List[Tuple[str, float]]:
        q_rewritten = self.rewriter.rewrite(q.text)
        hits = self.retriever.search(q_rewritten, self.cfg.k)
        candidates = [
            (doc_id, self.corpus_map[doc_id], score) for doc_id, score in hits
        ]
        reranked = self.reranker.rerank(q.text, candidates, top_k=self.cfg.k)
        return reranked


# -----------------------------
# CLI
# -----------------------------


def load_data(
    corpus_path: str, queries_path: str, qrels_path: str
) -> Tuple[List[Document], List[Query], Dict[str, Dict[str, int]]]:
    corpus = [
        Document(doc_id=rec["doc_id"], text=rec["text"])
        for rec in read_jsonl(corpus_path)
    ]
    queries = [
        Query(qid=rec["qid"], text=rec["text"]) for rec in read_jsonl(queries_path)
    ]
    # qrels to dict
    qrels_list = read_jsonl(qrels_path)
    qrels: Dict[str, Dict[str, int]] = {}
    for r in qrels_list:
        qrels.setdefault(r["qid"], {})[r["doc_id"]] = int(r.get("relevance", 1))
    return corpus, queries, qrels


def validate_data(corpus_path, queries_path, qrels_path, sample=5):
    corpus = [json.loads(l) for l in open(corpus_path, "r", encoding="utf-8")]
    queries = [json.loads(l) for l in open(queries_path, "r", encoding="utf-8")]
    qrels = [json.loads(l) for l in open(qrels_path, "r", encoding="utf-8")]

    corpus_ids = set(d["doc_id"] for d in corpus)
    query_ids = set(q["qid"] for q in queries)

    # Coverage checks
    qrels_qids = set(r["qid"] for r in qrels)
    qrels_docs = set(r["doc_id"] for r in qrels)

    missing_qids = sorted(list(qrels_qids - query_ids))[:20]
    missing_docs = sorted(list(qrels_docs - corpus_ids))[:20]

    # Per-qid coverage
    from collections import defaultdict

    rels_by_q = defaultdict(set)
    for r in qrels:
        if int(r.get("relevance", 1)) > 0:
            rels_by_q[r["qid"]].add(r["doc_id"])

    covered = 0
    for qid, docs in rels_by_q.items():
        if any(d in corpus_ids for d in docs):
            covered += 1

    print("=== DATA VALIDATION ===")
    print(f"#corpus_docs: {len(corpus_ids)}")
    print(f"#queries:     {len(query_ids)}")
    print(f"#qrels rows:  {len(qrels)}")
    print(f"#qrels qids:  {len(qrels_qids)}")
    print(f"qids in qrels but NOT in queries: {len(qrels_qids - query_ids)}")
    if missing_qids:
        print("  e.g.", missing_qids[:5])
    print(f"doc_ids in qrels but NOT in corpus: {len(qrels_docs - corpus_ids)}")
    if missing_docs:
        print("  e.g.", missing_docs[:5])
    print(
        f"qids with at least one relevant doc present in corpus: {covered}/{len(rels_by_q)}"
    )

    # Show a few problematic examples
    bad = [
        qid for qid, docs in rels_by_q.items() if not any(d in corpus_ids for d in docs)
    ]
    if bad:
        print("Example qids with 0 overlapping qrels:", bad[:sample])
    print("=======================")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    ap.add_argument(
        "--reranker",
        choices=["none", "crossencoder", "llm", "ce_llm"],
        default="crossencoder",
    )
    ap.add_argument(
        "--rewriter", choices=["identity", "hyde", "q2doc"], default="identity"
    )
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--dense_model", default=None)
    ap.add_argument("--ce_model", default=None)
    ap.add_argument("--gen_model", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--batch_size_ce", type=int, default=32)
    ap.add_argument("--max_queries", type=int, default=0, help="0 means all queries")
    ap.add_argument("--progress", action="store_true", help="print per-query progress")
    ap.add_argument(
        "--save_run",
        default="./run.jsonl",
        help="save ranked lists (qid, doc_id, rank, score)",
    )
    ap.add_argument(
        "--validate_only", action="store_true", help="validate IDs then exit"
    )
    ap.add_argument(
        "--eval_qrels_only",
        action="store_true",
        help="Evaluate only queries that have at least one qrel",
    )
    ap.add_argument(
        "--save_per_query_metrics",
        default=None,
        help="Optional path to save per-query metrics (CSV).",
    )
    ap.add_argument(
        "--tag",
        default=None,
        help="Optional label for this run (e.g., NF_A1_BM25_none)",
    )
    ap.add_argument(
        "--save_summary_json", default=None, help="Path to write aggregate summary JSON"
    )
    ap.add_argument(
        "--results_csv", default=None, help="Path to append a one-row summary CSV"
    )
    ap.add_argument("--ce_max_length", type=int, default=256)
    ap.add_argument("--ce_device", default=None)  # "cuda" to force GPU
    ap.add_argument("--ce_fp16", action="store_true")
    ap.add_argument("--gen_max_new_tokens", type=int, default=256)
    ap.add_argument("--gen_temperature", type=float, default=0.3)
    ap.add_argument("--dense_cache_dir", default=None)
    ap.add_argument("--dense_batch_size", type=int, default=128)
    ap.add_argument("--dense_device", default=None)  # e.g., "cuda"

    # LLM reranker controls
    ap.add_argument(
        "--llm_rank_model", default=None, help="e.g., ollama:qwen2.5:7b-instruct"
    )
    ap.add_argument(
        "--llm_rank_topk",
        type=int,
        default=50,
        help="how many candidates to LLM-rank (<= k)",
    )
    ap.add_argument(
        "--llm_rank_max_chars",
        type=int,
        default=900,
        help="truncate doc text for LLM scoring",
    )
    ap.add_argument("--llm_rank_temperature", type=float, default=0.2)
    ap.add_argument("--llm_rank_max_new_tokens", type=int, default=64)
    ap.add_argument(
        "--blend_alpha",
        type=float,
        default=0.6,
        help="weight for LLM score when blending with CE (ce_llm)",
    )

    args = ap.parse_args()

    if args.rewriter in ["hyde", "q2doc"]:
        test_rewriter = (
            HyDERewriter(LLMGenerator(model=args.gen_model))
            if args.rewriter == "hyde"
            else Query2DocRewriter(LLMGenerator(model=args.gen_model))
        )
        llm_preflight(test_rewriter)

    if args.seed is not None:
        set_seed(args.seed)

    if args.validate_only:
        validate_data(args.corpus, args.queries, args.qrels)
        return

    corpus, queries, qrels = load_data(args.corpus, args.queries, args.qrels)

    if args.eval_qrels_only:
        qids_with_qrels = set(qrels.keys())
        queries = [q for q in queries if q.qid in qids_with_qrels]

    cfg = RunConfig(
        retriever=args.retriever,
        reranker=args.reranker,
        rewriter=args.rewriter,
        k=args.k,
        dense_model=args.dense_model,
        ce_model=args.ce_model,
        gen_model=args.gen_model,
        ce_batch_size=args.batch_size_ce,
        seed=args.seed,
        max_queries=args.max_queries,
        progress=args.progress,
        ce_max_length=args.ce_max_length,
        ce_device=args.ce_device,  # e.g., "cuda" to force GPU
        ce_fp16=args.ce_fp16,
        gen_max_new_tokens=args.gen_max_new_tokens,
        gen_temperature=args.gen_temperature,
        llm_rank_model=args.llm_rank_model,
        llm_rank_topk=args.llm_rank_topk,
        llm_rank_max_chars=args.llm_rank_max_chars,
        llm_rank_temperature=args.llm_rank_temperature,
        llm_rank_max_new_tokens=args.llm_rank_max_new_tokens,
    )

    pipe = Pipeline(cfg, corpus)
    evaluator = Evaluator(qrels)

    ndcg10, mrr10, rec100 = [], [], []
    run_rows = []
    per_query_rows = []

    from time import time

    t0 = time()

    if cfg.max_queries and cfg.max_queries > 0:
        queries_iter = queries[: cfg.max_queries]
    else:
        queries_iter = queries

    for i, q in enumerate(queries_iter, start=1):
        ranked = pipe.run_query(q)
        ranked_ids = [d for d, _ in ranked]

        # compute per-query metrics (including Precision@K)
        nd = evaluator.ndcg_at_k(ranked_ids, q.qid, 10)
        mr = evaluator.mrr_at_k(ranked_ids, q.qid, 10)
        rc = evaluator.recall_at_k(ranked_ids, q.qid, min(100, args.k))
        p10 = evaluator.precision_at_k(ranked_ids, q.qid, 10)
        p20 = evaluator.precision_at_k(ranked_ids, q.qid, 20)

        # accumulate macro averages
        ndcg10.append(nd)
        mrr10.append(mr)
        rec100.append(rc)

        # save per-query row
        per_query_rows.append(
            {
                "qid": q.qid,
                "ndcg@10": nd,
                "mrr@10": mr,
                "recall@100": rc,
                "P@10": p10,
                "P@20": p20,
            }
        )

        # save run list
        for rank, (doc_id, score) in enumerate(ranked[: args.k], start=1):
            run_rows.append(
                {"qid": q.qid, "doc_id": doc_id, "rank": rank, "score": score}
            )

        if cfg.progress and (i % 10 == 0 or i == 1):
            elapsed = time() - t0
            print(
                f"[{i}/{len(queries_iter)}] elapsed={elapsed:.1f}s  ndcg@10(avg)={sum(ndcg10)/len(ndcg10):.4f}"
            )

    # ----- after the loop (you already have ndcg10/mrr10/rec100 lists) -----
    def avg(xs):
        return sum(xs) / max(1, len(xs))

    elapsed = time() - t0
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tag": args.tag,
        "corpus": args.corpus,
        "queries": args.queries,
        "qrels": args.qrels,
        "retriever": args.retriever,
        "dense_model": args.dense_model,
        "reranker": args.reranker,
        "ce_model": args.ce_model,
        "rewriter": args.rewriter,
        "gen_model": args.gen_model,
        "k": args.k,
        "seed": args.seed,
        "n_queries": len(queries_iter),
        "elapsed_sec": round(elapsed, 2),
        "eval_qrels_only": bool(args.eval_qrels_only),
        "metrics": {
            "ndcg@10": round(avg(ndcg10), 4),
            "mrr@10": round(avg(mrr10), 4),
            "recall@100": round(avg(rec100), 4),
            # Optionally aggregate precision too (macro mean of per-query P@K if you want):
            "P@10": round(
                avg([r["P@10"] for r in per_query_rows]) if per_query_rows else 0.0, 4
            ),
            "P@20": round(
                avg([r["P@20"] for r in per_query_rows]) if per_query_rows else 0.0, 4
            ),
        },
        "cutoffs": {"nDCG": 10, "MRR": 10, "Recall": 100},
        "runfile": args.save_run,
        "per_query_csv": args.save_per_query_metrics,
    }

    write_jsonl(args.save_run, run_rows)

    # Save summaries
    save_run_summary(summary, args.save_summary_json, args.results_csv)

    print(
        json.dumps(
            {
                "n_queries": len(queries_iter),
                "ndcg@10": round(sum(ndcg10) / len(ndcg10), 4),
                "mrr@10": round(sum(mrr10) / len(mrr10), 4),
                "recall@100": round(sum(rec100) / len(rec100), 4),
            },
            indent=2,
        )
    )


def llm_preflight(rewriter_obj):
    try:
        if hasattr(rewriter_obj, "llm"):  # HyDE/Query2Doc
            _ = rewriter_obj.llm.generate("Ping.")  # tiny call
    except Exception as e:
        print(f"[LLM preflight] Failed: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
