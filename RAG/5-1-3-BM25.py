import json
import time
import requests
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime, timedelta
from BestMatch_25_lexical_search import BM25Index

# -------- functions FIRST --------
# Chunk by section
import re


def chunk_by_section(document_text):
    pattern = r"\n## "
    return re.split(pattern, document_text)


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

# 1. Chunk the text by section
chunks = chunk_by_section(text)
print("chunk 0: ", chunks[0])

# 2. Create a BM25 store and add each chunk to it
store = BM25Index()

for chunk in chunks:
    store.add_document({"content": chunk})

# 3. Search the store
results = store.search("What happened with INC-2023-Q4-011?", 3)

for doc, distance in results:
    print(distance, "\n", doc["content"][0:200], "\n----\n")