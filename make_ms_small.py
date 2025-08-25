# make_ms_small.py
import os, json, random, argparse


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in_dir",
        required=True,
        help="Folder with corpus.jsonl, queries.jsonl, qrels.jsonl",
    )
    ap.add_argument("--out_dir", required=True, help="Output folder for the subset")
    ap.add_argument(
        "--target_total",
        type=int,
        default=500_000,
        help="Total docs to keep (including all positives)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    corpus_path = os.path.join(args.in_dir, "corpus.jsonl")
    queries_path = os.path.join(args.in_dir, "queries.jsonl")
    qrels_path = os.path.join(args.in_dir, "qrels.jsonl")

    # Collect all positive doc_ids from qrels
    pos_docs = set()
    qrels_all = []
    for r in load_jsonl(qrels_path):
        qrels_all.append(r)
        if int(r.get("relevance", 1)) > 0:
            pos_docs.add(r["doc_id"])

    # Stream corpus, bucket positives vs. candidates for negatives
    positives, negatives = [], []
    for rec in load_jsonl(corpus_path):
        if rec["doc_id"] in pos_docs:
            positives.append(rec)
        else:
            negatives.append(rec)

    need = max(0, args.target_total - len(positives))
    if need > 0 and negatives:
        random.shuffle(negatives)
        negatives = negatives[:need]
    else:
        negatives = []

    small_corpus = positives + negatives
    kept_ids = set(d["doc_id"] for d in small_corpus)

    # Filter qrels to only docs that exist in the subset (should keep all positives)
    qrels_small = [r for r in qrels_all if r["doc_id"] in kept_ids]

    # Write outputs
    write_jsonl(os.path.join(args.out_dir, "corpus.jsonl"), small_corpus)
    # Keep queries unchanged (you already run --eval_qrels_only)
    with open(queries_path, "r", encoding="utf-8") as f_in, open(
        os.path.join(args.out_dir, "queries.jsonl"), "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            f_out.write(line)
    write_jsonl(os.path.join(args.out_dir, "qrels.jsonl"), qrels_small)

    # Report
    n_pos = len(positives)
    n_neg = len(negatives)
    print(f"Subset written to {args.out_dir}")
    print(
        f"Positives kept: {n_pos}  |  Negatives sampled: {n_neg}  |  Total: {n_pos + n_neg}"
    )
    # Rough RAM for embeddings (float32) = total * 384 * 4 bytes
    approx_gb = (n_pos + n_neg) * 384 * 4 / (1024**3)
    print(f"Approx RAM for dense embeddings: ~{approx_gb:.2f} GiB")


if __name__ == "__main__":
    main()
