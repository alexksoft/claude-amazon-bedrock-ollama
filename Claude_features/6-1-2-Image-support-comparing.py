import requests
import base64


url = "http://192.168.0.101:11434/api/chat"

# Supported Vision models
# These are known multimodal models. Vision works ONLY with multimodal models.
# model_id = "llava"
# model_id = "llava:13b"
# model_id = "qwen2.5vl"
model_id = "moondream" #1.8Gb
# model_id = "bakllava"
# model_id = "gemma3"

# -------- functions --------
def add_user_message_ollama(messages, text):
    user_message = {
        "role": "user",
        "content": text
    }
    messages.append(user_message)

def add_assistant_message_returned_ollama(messages, text):
    messages.append(text)

def add_assistant_message_manual_ollama(messages, text):
    assistant_message = {
        "role": "assistant",
        "content": text
    }
    messages.append(assistant_message)

def chat(messages, system=None, temperature=0.0, stop_sequences=[] ,tools=None):
    params = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 2048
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
        response = requests.post(url, json=params, timeout=3000)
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

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# -------- usage --------
with open("./images/prop3.png", "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode("utf-8")

img1 = encode_image("./images/multi-images.png")
img2 = encode_image("./images/multimodal-example1-min.png")

messages = []

messages.append({
        "role": "user",
        "content": "Compare these two images and describe the differences.",
        "images": [img1, img2]
    })

response = chat(messages)

print(response["message"])
