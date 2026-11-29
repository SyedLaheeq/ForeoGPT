
from rag.embeddings import create_embedding
from rag.vectorstore import search_database


def retrieve_information(query):
    query_embedding = create_embedding(query)

    results = search_database(
        query_embedding,
        n_results=3
    )

    return results


if __name__ == "__main__":

    queries = [
        "What skincare guidance is relevant to visible skin redness?",
        "What are the features and modes of the FOREO UFO device?"
    ]

    for query in queries:

        print("\n" + "=" * 60)
        print("QUERY:", query)
        print("=" * 60)

        results = retrieve_information(query)

        for i, document in enumerate(results["documents"][0]):

            print(f"\nResult {i + 1}")
            print("ID:", results["ids"][0][i])
            print("Metadata:", results["metadatas"][0][i])
            print("Distance:", round(results["distances"][0][i], 4))
            print("Document:", document)
