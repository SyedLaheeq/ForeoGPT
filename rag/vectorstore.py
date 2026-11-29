
import chromadb


DB_PATH = "knowledge/vectorstore/chroma"
COLLECTION_NAME = "skin_knowledge"

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


def reset_collection():
    """
    Delete and recreate the collection for a clean ingestion.
    Existing records in this collection will be permanently removed.
    """
    global collection

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception as exc:
        # Continue if the collection does not exist.
        if "does not exist" not in str(exc).lower():
            raise

    collection = client.create_collection(
        name=COLLECTION_NAME
    )

    return collection


def add_documents(documents, embeddings, ids, metadatas):
    """
    Insert or update documents, embeddings, IDs and metadata.
    """

    if not (
        len(documents)
        == len(embeddings)
        == len(ids)
        == len(metadatas)
    ):
        raise ValueError(
            "Documents, embeddings, IDs and metadata "
            "must all have the same length."
        )

    if not documents:
        return

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )


def search_database(query_embedding, n_results=3):
    """
    Retrieve the most similar documents from ChromaDB.
    """

    if collection.count() == 0:
        return {
            "documents": [[]],
            "ids": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    n_results = min(n_results, collection.count())

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results
