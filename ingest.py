"""Step 2: split each cleaned document into chunks, embed them, store them in Chroma.

Run again after changing the chunk size or embedding model: the collection is
rebuilt from scratch so old and new chunks never mix.
"""
import pathlib

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import config


def parse(path):
    raw = path.read_text(encoding="utf-8")
    _, header, body = raw.split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
    return meta, body.strip()


def main():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\nQ: ", "\n\n", "\n", ". ", " "],
    )
    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    if config.COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION)
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas = [], [], []
    for path in sorted(pathlib.Path("data/clean").glob("*.md")):
        meta, body = parse(path)
        for j, chunk in enumerate(splitter.split_text(body)):
            # Put the title in the chunk so retrieval knows what topic it is about.
            docs.append(f"{meta.get('agency', '')} - {meta.get('title', '')}\n{chunk}")
            metas.append({**meta, "file": path.name, "chunk": j})
            ids.append(f"{path.stem}-{j}")

    vectors = model.encode(["passage: " + d for d in docs], normalize_embeddings=True,
                           show_progress_bar=True, batch_size=32)
    col.add(ids=ids, documents=docs, embeddings=vectors.tolist(), metadatas=metas)
    print(f"Stored {len(ids)} chunks from {len(set(m['file'] for m in metas))} files")


if __name__ == "__main__":
    main()
