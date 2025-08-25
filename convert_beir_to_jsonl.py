import os, json, argparse


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_tsv(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n").split("\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--beir_dir",
        required=True,
        help="folder containing corpus.jsonl, queries.jsonl, and qrels/*.tsv",
    )
    ap.add_argument("--qrels", default="qrels/dev.tsv")
    ap.add_argument("--out_dir", default="./data_beir")
    args = ap.parse_args()

    # corpus: { "_id": "...", "text": "...", "title": "..." }
    corpus = []
    for rec in load_jsonl(os.path.join(args.beir_dir, "corpus.jsonl")):
        text = ((rec.get("title") or "") + ". " + (rec.get("text") or "")).strip()
        corpus.append({"doc_id": rec["_id"], "text": text})
    write_jsonl(f"{args.out_dir}/corpus.jsonl", corpus)

    # queries: { "_id": "...", "text": "..." }
    queries = []
    for rec in load_jsonl(os.path.join(args.beir_dir, "queries.jsonl")):
        queries.append({"qid": rec["_id"], "text": rec["text"]})
    write_jsonl(f"{args.out_dir}/queries.jsonl", queries)

    # qrels: handle 3- or 4-column TSVs and skip header
    qrels = []
    first = True
    for parts in load_tsv(os.path.join(args.beir_dir, args.qrels)):
        if first:
            # detect header if last column isn't an integer
            try:
                _ = int(parts[-1])
            except ValueError:
                first = False
                continue
            first = False

        if len(parts) == 4:
            qid, _, did, rel = parts
        elif len(parts) == 3:
            qid, did, rel = parts
        else:
            # skip weird lines safely
            continue

        try:
            rel = int(rel)
        except ValueError:
            # skip any non-numeric rows just in case
            continue

        qrels.append({"qid": qid, "doc_id": did, "relevance": rel})

    write_jsonl(f"{args.out_dir}/qrels.jsonl", qrels)


if __name__ == "__main__":
    main()
