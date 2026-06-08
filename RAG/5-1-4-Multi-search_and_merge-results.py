import json
import time
import requests
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime, timedelta
from vector_database_impl import VectorIndex
from BestMatch_25_lexical_search import BM25Index
from merge_results import Retriever

url = "http://192.168.0.101:11434/api/embed"
# embedding_model_id = "nomic-embed-text"
# embedding_model_id = "mxbai-embed-large"
# embedding_model_id = "bge-m3"
embedding_model_id = "qwen3-embedding:8b"
# embedding_model_id = "embeddinggemma"

# -------- functions FIRST --------
# Chunk by section
import re


def chunk_by_section(document_text):
    pattern = r"\n## "
    return re.split(pattern, document_text)

def generate_embedding(
    text,
    embedding_model_id=embedding_model_id
):
    request_body = {
        "input": text,
        "model": embedding_model_id
    }

    # request_json = json.dumps(request_body)
    try:
        response = requests.post(
            url,
            json=request_body,   # <-- dict, NOT json.dumps(...)
            timeout=300
        )

        print("Raw:", response.text)

        response.raise_for_status()

        embeddings = response.json()["embeddings"][0]
        return embeddings
    except requests.exceptions.Timeout:
        print("Timeout: Ollama did not answer in 300 seconds.")

    except Exception as e:
        print("Error:", e)





def print_json_string_object(json_string):
    data = json.loads(json_string)  # string → dict/list
    print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))

def print_json_object(json_object):
    print(json.dumps(json_object, indent=2, ensure_ascii=False).replace("\\n", "\n"))

def print_json_string_list(data):
    for item in data:
        if "output" in item and "content" in item["output"]:
            item["output"]["content"] = item["output"]["content"].strip()

    print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))

def print_messages_array(messages):
    for msg in messages:
        print_json_object(msg)

# -------- usage AFTER --------
# Chunk source text by section
with open("./report.md", "r") as f:
    text = f.read()

chunks = chunk_by_section(text)

# Create a vector index, a bm25 index, then use them to create a Retriever
vector_index = VectorIndex(embedding_fn=generate_embedding)
bm25_index = BM25Index()

retriever = Retriever(bm25_index, vector_index)

# Add all chunks to the retriever, which internally passes them along to both indexes
for chunk in chunks:
    retriever.add_document({"content": chunk})

results = retriever.search("what did the eng team do with INC-2023-Q4-011?", 3)

for doc, score in results:
    print(score, "\n", doc["content"][0:200], "\n---\n")

