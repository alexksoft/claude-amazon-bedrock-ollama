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

def add_user_message_ollama(messages, text):
    user_message = {
        "role": "user",
        "content": text
    }
    messages.append(user_message)
    
def add_assistant_message_ollama(messages, text):
    # assistant_message = {
    #     "role": "assistant", 
    #     "content": text
    # }
    # messages.append(assistant_message)
    messages.append(text)

def chat(messages, system=None, temperature=1.0):
    params = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 100
        }
    }
    
    if system:
        params["system"] = [{"text": system}]
        
    try:   
        response = requests.post(url, json=params, timeout=60)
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
messages = []

add_user_message_ollama(messages, "How do I host a Postgres database?")
text = chat(messages, system="You are an AWS Support specialist")

print(text)