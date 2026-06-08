import json
import time
import requests
from IPython.core.magics import execution

url = "http://192.168.0.101:11434/api/chat"
# model_id = "qwen3-coder-next:latest"
model_id = "qwen3.6:latest"
# model_id = "deepseek-coder:6.7b"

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

def chat(messages, system=None, temperature=1.0, stop_sequences=[]):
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
        params["system"] = [{"text": system}]
        
    if stop_sequences:
        params["options"]["stop"] = stop_sequences
            
    try:   
        print("params:", params)
        response = requests.post(url, json=params, timeout=300)
        print("Status:", response.status_code)
        print("Raw:", response.text)
    
        data = response.json()
        message = data.get("message", {})
        if not message.get("content") and message.get("thinking"):
            message["content"] = message["thinking"]
        return message
    except requests.exceptions.Timeout:
        print("Timeout: Ollama did not answer in 300 seconds.")
    
    except Exception as e:
        print("Error:", e)


def generate_dataset():
    prompt = """
Generate a evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts
that generate Python, JSON, or Regex specifically for AWS-related tasks. Generate an array of JSON objects,
each representing task that requires Python, JSON, or a Regex to complete.

Example output:
```json
[
    {
        "task": "Description of task",
        "format": "json" or "python" or "regex",
        "solution_criteria": "Key criteria for evaluating the solution"
    },
    ...additional
]
```

* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a regular expression.
* Focus on tasks that do not require writing much code

Please generate 3 objects.
"""
    messages = []
    add_user_message_ollama(messages, prompt)
    add_assistant_message_manual_ollama(messages, "```json")
    text = chat(messages, stop_sequences=["```"])
    return json.loads(text.get("content"))

# -------- usage AFTER --------

dataset = generate_dataset()
with open("2-1-1-dataset-" + str(time.time()) + ".json", "w") as f:
    json.dump(dataset, f, indent=2)
print(dataset)
