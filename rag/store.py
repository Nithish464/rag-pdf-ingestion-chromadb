"""Stage 6: ChromaDB persistence (single writer, batched upsert, precomputed vectors)."""

def get_collection(path: str, name: str, reset: bool = False):
    import chromadb  # lazy: keeps spawned parser workers (Windows) from importing it
    client = chromadb.PersistentClient(path=path)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    try:  # Chroma >= 1.x configuration API
        col = client.get_or_create_collection(
            name, configuration={"hnsw": {"space": "cosine", "ef_construction": 100}})
    except Exception:  # older versions
        col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    return client, col


def upsert_batches(client, col, ids, vecs, docs, metas, batch: int = 1000):
    limit = min(batch, client.get_max_batch_size())
    for i in range(0, len(ids), limit):
        col.upsert(ids=ids[i:i + limit], embeddings=vecs[i:i + limit],
                   documents=docs[i:i + limit], metadatas=metas[i:i + limit])