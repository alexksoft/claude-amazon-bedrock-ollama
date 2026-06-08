import json
import time
import requests
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime, timedelta

url = "http://192.168.0.101:11434/api/embed"
embedding_model_id = "nomic-embed-text"
# embedding_model_id = "mxbai-embed-large"
# embedding_model_id = "bge-m3"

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
with open("./report.md", "r") as f:
    text = f.read()

chunks = chunk_by_section(text)
print("chunk 0: ", chunks[0])
generate_embedding(chunks[0])
