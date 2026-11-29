
import json
import os

from rag.embeddings import create_embedding
from rag.vectorstore import add_documents, reset_collection


DATA_PATH = "knowledge/raw"

documents = []
embeddings = []
ids = []
metadatas = []


for root, dirs, files in os.walk(DATA_PATH):

    for file in sorted(files):

        if not file.endswith(".json"):
            continue

        path = os.path.join(root, file)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert the JSON document into text for embedding.
        text = json.dumps(data, indent=2, ensure_ascii=False)

        # Create a stable ID from the filename and parent folder.
        relative_path = os.path.relpath(path, DATA_PATH)
        relative_path = relative_path.replace("\\", "/")

        document_id = os.path.splitext(
            relative_path
        )[0].replace("/", "_")

        # Assign a category based on the document content.
        if "condition" in data:
            category = "dermatology"
            topic = data["condition"]

        elif "device" in data:
            category = "product"
            topic = data["device"]

        else:
            category = "general"
            topic = os.path.splitext(file)[0]

        # Generate the embedding before modifying the database.
        embedding = create_embedding(text)

        documents.append(text)
        embeddings.append(embedding)
        ids.append(document_id)

        metadatas.append({
            "source": relative_path,
            "category": category,
            "topic": str(topic),
            "filename": file
        })


if not documents:
    raise RuntimeError(
        f"No JSON documents found in {DATA_PATH}"
    )


# Clean rebuild: remove the previous collection.
reset_collection()

# Insert all documents into the new collection.
add_documents(
    documents=documents,
    embeddings=embeddings,
    ids=ids,
    metadatas=metadatas
)


print(f"\nSuccessfully indexed {len(documents)} documents.")

for document_id, metadata in zip(ids, metadatas):
    print(
        f"- {document_id}: "
        f"{metadata['category']} | "
        f"{metadata['topic']}"
    )
