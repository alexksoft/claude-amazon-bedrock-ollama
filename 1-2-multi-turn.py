import requests
from IPython.core.magics import execution

url = "http://192.168.0.101:11434/api/chat"
model_id = "qwen3-coder-next:latest"
# payload = {
#     "model": "qwen3-coder-next:latest",
#     "prompt": "what is 1+1",
#     "stream": False,
#     "options": {
#         "temperature": 0.1,
#         "num_predict": 20
#     }
# }

# -------- functions FIRST --------
def add_user_message_claude(messages, text):
    user_message = {
        "role": "user",
        "content": [
            {"text": text}
        ]
    }
    messages.append(user_message)

def add_user_message_ollama(messages, text):
    user_message = {
        "role": "user",
        "content": text
    }
    messages.append(user_message)

def add_assistant_message_claude(messages, text):
    assistant_message = {
        "role": "assistant", 
        "content": [
            {"text": text}
        ]
    }
    messages.append(assistant_message)
    
def add_assistant_message_ollama(messages, text):
    # assistant_message = {
    #     "role": "assistant", 
    #     "content": text
    # }
    # messages.append(assistant_message)
    messages.append(text)

def chat(messages):
    payload = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 100
        }
    }
    try:   
        response = requests.post(url, json=payload, timeout=60)
        print("Status:", response.status_code)
        print("Raw:", response.text)
    
        data = response.json()
        # print("Answer:", data.get("message")
        return data.get("message")
    except requests.exceptions.Timeout:
        print("Timeout: Ollama did not answer in 60 seconds.")
    
    except Exception as e:
        print("Error:", e)

# -------- usage AFTER --------

# Make a starting list of messages
messages = []

# Add in the initial user question of "What's 1+1?"
add_user_message_ollama(messages, "What's 1+1?")

# Pass the list of messages into chat to get an answer
answer = chat(messages)

print(answer)

# Take the answer and add it as an assistant message into our list
add_assistant_message_ollama(messages, answer)

print(messages)

# Add in the user's followup question
add_user_message_ollama(messages, "And 3 more added to that?")

print(messages)

# Call chat again with the list of messages to get a final answer
answer = chat(messages)
print(answer.get("content"))
