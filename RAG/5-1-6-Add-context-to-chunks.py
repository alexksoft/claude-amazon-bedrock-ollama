import json
import time
import requests
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime, timedelta
from vector_database_impl import VectorIndex
from BestMatch_25_lexical_search import BM25Index
from merge_results_re_ranking import Retriever


url = "http://192.168.0.101:11434/api/chat"
# model_id = "qwen3-coder-next:latest"
# model_id = "qwen3.6:latest"
# model_id = "deepseek-coder:6.7b"
# model_id = "gemma4:e4b"
model_id = "qwen2.5:7b-instruct-q4_K_M"
# model_id = "qwen2.5:32b"
# model_id = "llama3.3"
# model_id = "gemma4:e4b"
# model_id = "gemma4:e2b"
# model_id = "gemma4:26b"
# model_id = "gemma2:2b"

embed_url = "http://192.168.0.101:11434/api/embed"
# embedding_model_id = "nomic-embed-text"
# embedding_model_id = "mxbai-embed-large"
embedding_model_id = "bge-m3"
# embedding_model_id = "qwen3-embedding:8b"
# embedding_model_id = "embeddinggemma"

# -------- functions FIRST --------
def add_user_message_ollama(messages, text):
    user_message = {
        "role": "user",
        "content": text
    }
    messages.append(user_message)

def add_assistant_message_returned_ollama(messages, text):
    # assistant_message = {
    #     "role": "assistant",
    #     "content": text
    # }
    # messages.append(assistant_message)
    messages.append(text)

def add_assistant_message_manual_ollama(messages, text):
    assistant_message = {
        "role": "assistant",
        "content": text
    }
    messages.append(assistant_message)
    # messages.append(text)

def chat(messages, system=None, temperature=0.0, stop_sequences=[] ,tools=None):
    params = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 2048
            # ,"stop": stop_sequences
        }
    }

    if system:
        params["system"] = system

    if stop_sequences:
        params["options"]["stop"] = stop_sequences

    if tools:
        params["tools"] = tools

    try:
        print("params:", params)
        response = requests.post(url, json=params, timeout=300)
        print("Status:", response.status_code)
        print("Raw:", response.text)
        return response.json()
        # data = response.json()
        # message = data.get("message", {})
        # if not message.get("content") and message.get("thinking"):
        #     message["content"] = message["thinking"]
        # return message
    except requests.exceptions.Timeout:
        print("Timeout: Ollama did not answer in 300 seconds.")

    except Exception as e:
        print("Error:", e)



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
            embed_url,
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

# Reranker function
def reranker_fn(docs, query_text, k):
    joined_docs = "\n".join(
        [
            f"""
        <document>
        <document_id>{doc["id"]}</document_id>
        <document_content>{doc["content"]}</document_content>
        </document>
        """
            for doc in docs
        ]
    )

    prompt = f"""
    You are about to be given a set of documents, along with an id of each.
    Your task is to select the {k} most relevant documents to answer the user's question.

    Here is the user's question:
    <question>
    {query_text}
    </question>

    Here are the documents to select from:
    <documents>
    {joined_docs}
    </documents>

    Respond in the following format:
    ```json
    {{
        "document_ids": str[] # List document ids, {k} elements long, sorted in order of decreasing relevance to the user's query.
    }}
    ```
    """

    messages = []
    add_user_message_ollama(messages, prompt)
    add_assistant_message_manual_ollama(messages, "```json")
    print_messages_array(messages)
    result = chat(messages, stop_sequences=["```"])
    print(result)
    return json.loads(result["message"]["content"])["document_ids"]

# Add context to a single chunk
def add_context(text_chunk, source_text):
    prompt = f"""
    Write a short and succinct snippet of text to situate this chunk within the
    overall source document for the purposes of improving search retrieval of the chunk.

    Here is the original source document:
    <document>
    {source_text}
    </document>

    Here is the chunk we want to situate within the whole document:
    <chunk>
    {text_chunk}
    </chunk>

    Answer only with the succinct context and nothing else.
    """

    messages = []

    add_user_message_ollama(messages, prompt)
    result = chat(messages)

    return result["message"]["content"] + "\n" + text_chunk
# -------- usage AFTER --------
# Chunk source text by section
with open("./report.md", "r") as f:
    text = f.read()

chunks = chunk_by_section(text)

add_context(chunks[5], text)

# Create a vector index, a bm25 index, then use them to create a Retriever
vector_index = VectorIndex(embedding_fn=generate_embedding)
bm25_index = BM25Index()

retriever = Retriever(bm25_index, vector_index, reranker_fn=reranker_fn)

# Add context to each chunk, then add to the retriever
num_start_chunks = 2
num_prev_chunks = 2

for i, chunk in enumerate(chunks):
    context_parts = []

    # Initial set of chunks from the start of the doc
    context_parts.extend(chunks[: min(num_start_chunks, len(chunks))])

    # Additional chunks ahead of the current chunk we're contextualizing
    start_idx = max(0, i - num_prev_chunks)
    context_parts.extend(chunks[start_idx:i])

    context = "\n".join(context_parts)

    contextualized_chunk = add_context(chunk, context)
    retriever.add_document({"content": contextualized_chunk})

results = retriever.search("what did the eng team do with INC-2023-Q4-011?", 3)

for doc, score in results:
    print(score, "\n", doc["content"][0:200], "\n---\n")
