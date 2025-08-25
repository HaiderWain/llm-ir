# Large Language Models for Query Rewriting and Document Ranking

> MSc Dissertation (University of Essex), Experiments on NFCorpus and MS MARCO evaluating BM25, dense retrieval, LLM-based query rewriting (HyDE/Query2Doc), and neural reranking (Cross-Encoder / LLM).

## Highlights
- Modular, end‑to‑end IR pipeline: **rewrite → retrieve → rerank → evaluate**
- Reproducible experiment presets for **A‑series (NFCorpus)**, **B‑series (MS MARCO)**, and **C‑series (LLM rewriter + LLM reranker on NFCorpus)**
- Standard IR metrics: **nDCG@K**, **MRR@K**, **Recall@K**, **P@K**
- Outputs per‑query metrics CSV + summary JSON, ready for LaTeX tables/figures

---

## Repository Structure
```
├─ msmarco/                     # NFCorpus (dataset)
├─ nfcorpus/                    # MS MARCO (complete dataset)
├─ data_nfcorpus/               # NFCorpus (converted dataset corpus.jsonl, queries.jsonl, qrels jsonl)
├─ data_msmarco/                # MS MARCO (small) (converted and sliced dataset, corpus.jsonl, queries.jsonl, qrels.jsonl)
├─ runs/                        # Saved runs, per-query metrics, summaries
├─ llm_ir_pipeline.py           # Main CLI: rewrite → retrieve → rerank → evaluate
├─ convert_beir_to_jsonl.py     # Utility: convert BEIR datasets to this pipeline's format
├─  make_ms_small.py            # Utility: downsample MS MARCO corpus for lighter experiments
├─ requirements.txt             # pip alternative
└─ README.md
```

---

## Setup
### Install libraries
```bash
pip install -r requirements.txt
```
### Download datasets from here (NFCorpus and MSMarco)
```
https://huggingface.co/datasets/BeIR/nfcorpus
```

### Convert dataset to a standard format using the following files
```
convert_beir_to_jsonl.py
```
```
make_ms_small.py
```

### Ollama
You will also need to download Local Llama models from here: https://ollama.com/


### Model assets
- **Sentence-Transformers** (e.g., `all-MiniLM-L6-v2`) will auto‑download on first use.
- **FAISS** is used for dense retrieval (CPU by default; GPU optional).
- **Cross-Encoder**: e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`.


---

## Data
Place JSONL files as:
```
data_nfcorpus/{corpus.jsonl, queries.jsonl, qrels.jsonl}
data_msmarco/{corpus.jsonl, queries.jsonl, qrels.jsonl}
```
Each JSONL line:
- **Corpus:** `{"doc_id": "D1", "text": "document text ..."}`
- **Queries:** `{"qid": "Q1", "text": "query text ..."}`
- **Qrels:** `{"qid": "Q1", "doc_id": "D1", "relevance": 1}`

---

## Running Experiments
### Common flags
```
python llm_ir_pipeline.py \
  --corpus PATH --queries PATH --qrels PATH \
  --retriever {bm25|dense} \
  --dense_model sentence-transformers/all-MiniLM-L6-v2 \
  --reranker {none|crossencoder|llm} \
  --llm_rank_model "ollama:qwen2.5:7b-instruct" \
  --llm_rank_topk 50 --llm_rank_max_chars 900 \
  --llm_rank_max_new_tokens 64 --llm_rank_temperature 0.2 \
  --rewriter {identity|hyde|q2doc} \
  --k 50 --seed 42 --eval_qrels_only --progress \
  --tag TAG_NAME \
  --save_run runs/run.jsonl \
  --save_per_query_metrics runs/metrics.csv \
  --save_summary_json runs/summary.json
```

### Example: NFCorpus A1 (BM25 baseline)
```bash
python llm_ir_pipeline.py \
  --corpus data_nfcorpus/corpus.jsonl \
  --queries data_nfcorpus/queries.jsonl \
  --qrels  data_nfcorpus/qrels.jsonl \
  --retriever bm25 --rewriter identity --reranker none \
  --k 100 --seed 42 --eval_qrels_only --progress \
  --tag NF_A1_BM25 \
  --save_run runs/nf_a1_bm25.jsonl \
  --save_per_query_metrics runs/nf_a1_bm25_metrics.csv \
  --save_summary_json runs/nf_a1_bm25_summary.json \
  --results_csv runs/all_results_log.csv
```

### Example: NFCorpus A4 (HyDE + BM25 + CE)
```bash
python llm_ir_pipeline.py \
  --corpus data_nfcorpus/corpus.jsonl \
  --queries data_nfcorpus/queries.jsonl \
  --qrels  data_nfcorpus/qrels.jsonl \
  --retriever bm25 --rewriter hyde --reranker crossencoder \
  --k 200 --seed 42 --eval_qrels_only --progress \
  --tag NF_A4_HyDE_BM25_CE \
  --save_run runs/nf_a4.jsonl \
  --save_per_query_metrics runs/nf_a4_metrics.csv \
  --save_summary_json runs/nf_a4_summary.json
  --results_csv runs/all_results_log.csv
```

### Example: NFCorpus C8 (Dense + LLM reranker)
```bash
python llm_ir_pipeline.py \
  --corpus data_nfcorpus/corpus.jsonl \
  --queries data_nfcorpus/queries.jsonl \
  --qrels  data_nfcorpus/qrels.jsonl \
  --retriever dense --dense_model sentence-transformers/all-MiniLM-L6-v2 \
  --rewriter hyde --reranker llm \
  --llm_rank_model "ollama:qwen2.5:7b-instruct" \
  --llm_rank_topk 50 --llm_rank_max_chars 900 \
  --k 200 --seed 42 --eval_qrels_only --progress \
  --tag NF_C8_Dense_LLMrank \
  --save_run runs/nf_c8.jsonl \
  --save_per_query_metrics runs/nf_c8_metrics.csv \
  --save_summary_json runs/nf_c8_summary.json
  --results_csv runs/all_results_log.csv
```
**B1–B5** mirror the A‑series but point to `data_msmarco/…`

---

## Outputs
- `runs/*_metrics.csv`: per‑query metrics
- `runs/*_summary.json`: aggregated metrics (nDCG@10, MRR@10, Recall@100/200, P@10/P@20, runtime)
- `runs/*.jsonl`: ranked lists (qid, doc_id, score, rank, etc.)

---

## Reproducibility
- Set seeds (`--seed 42`) wherever supported.
- Record exact model names/versions in `--tag` or run configs.
- Hardware: 🔧 fill in  
  - CPU/GPU (e.g., **Ryzen 5 5600**, **RTX 3080**, **32GB RAM**)
  - OS (Windows 11 + WSL2 / Ubuntu xx.xx)
- For heavy LLM runs, log `--llm_rank_*` parameters.

---

## Performance Notes
- **LLM rewrite + LLM rerank** yields the best effectiveness but is **computationally expensive**.
- Use smaller `--k`, reduce `--llm_rank_topk`, or limit `--llm_rank_max_chars` to control latency.

---

## Troubleshooting
- **FAISS GPU**  
  If available, install GPU build and enable it in your retriever (optional).

---

## Citing
If you use this code or results, please cite the dissertation and any upstream models/datasets (NFCorpus, MS MARCO, Sentence‑Transformers, CrossEncoder, etc.).  
Add your BibTeX here:
```bibtex
@misc{wain2025llm_ir,
  author = {Wain, Haider},
  title = {Large Language Models for Query Rewriting and Document Ranking},
  howpublished = {University of Essex MSc Dissertation},
  year = {2025},
  note = {GitLab: <repo URL>}
}
```

---

## Acknowledgements
Supervision and guidance by **Dr. Richard Sutcliffe**. Thanks to the **University of Essex** MSc Advanced Computer Science programme for the foundational courses that supported this work.

---
