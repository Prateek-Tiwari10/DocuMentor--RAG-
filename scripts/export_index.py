"""Copy the part of the index the live demo needs into deploy/index/, for the Docker image.

Only the default strategy's collection, its BM25 indexes and the language vocabulary are copied:
about 16 MB instead of the whole data/ folder. Vectors are copied as stored, so no model is loaded.
The image's build-time self-check (documentor.api.selfcheck) confirms the copy still retrieves
as well as the evaluated index.
"""
import argparse
import json
import shutil
from datetime import datetime

from qdrant_client import QdrantClient, models

from documentor.config import collection_name, load_config, resolve
from documentor.retrieval.bm25 import index_path
from documentor.store.qdrant_store import where


def copy_collection(src: QdrantClient, dst: QdrantClient, name: str, batch: int = 500) -> int:
    dst.create_collection(name, vectors_config=src.get_collection(name).config.params.vectors)
    copied, offset = 0, None
    while True:
        points, offset = src.scroll(name, limit=batch, offset=offset, with_payload=True, with_vectors=True)
        dst.upsert(name, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
        copied += len(points)
        if offset is None:
            return copied


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Export the runtime index for the Docker image.")
    ap.add_argument("--out", default="deploy/index", help="output folder, relative to the repo root")
    args = ap.parse_args()

    strategy, model = cfg["retrieval"]["strategy"], cfg["embedding"]["model"]
    name = collection_name(strategy, model)
    languages = cfg["corpus"]["languages"]
    out = resolve(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "bm25").mkdir(parents=True)

    src = QdrantClient(path=str(resolve(cfg["store"]["qdrant_path"])))
    dst = QdrantClient(path=str(out / "qdrant"))
    total = copy_collection(src, dst, name)
    counts = {lang: dst.count(name, count_filter=where(lang), exact=True).count for lang in languages}
    expected = {lang: src.count(name, count_filter=where(lang), exact=True).count for lang in languages}
    src.close()
    dst.close()
    if counts != expected:
        raise SystemExit(f"copy mismatch: {counts} != {expected}")

    bm25 = {}
    for lang in languages:
        path = index_path(cfg, name, lang)
        shutil.copy2(path, out / "bm25" / path.name)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["chunk_count"] != counts[lang]:
            raise SystemExit(f"BM25 {lang} has {meta['chunk_count']} chunks, the collection {counts[lang]}")
        bm25[lang] = path.name
    shutil.copy2(resolve(cfg["language"]["vocab_path"]), out / "language_vocab.json")

    manifest_path = resolve(cfg["index"]["manifest_path"])
    corpus_commit = json.loads(manifest_path.read_text())["corpus_commit"] if manifest_path.exists() else ""
    manifest = {"collection": name, "strategy": strategy, "model": model,
                "model_revision": cfg["embedding"].get("revision"), "corpus_commit": corpus_commit,
                "chunks": counts, "bm25": bm25, "exported_at": datetime.now().isoformat(timespec="seconds")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {total} chunks of {name} ({counts}) to {out}")


if __name__ == "__main__":
    main()
