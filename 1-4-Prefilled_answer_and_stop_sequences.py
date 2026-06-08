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
            "num_predict": 100
            # ,"stop": stop_sequences
        }
    }
    
    if system:
        params["system"] = [{"text": system}]
        
    if stop_sequences:
        params["options"]["stop"] = stop_sequences
            
    try:   
        print("params:", params)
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
add_user_message_ollama(messages, "Is coffee or tea better for breakfast?")
add_assistant_message_manual_ollama(messages, "Coffee is better because")
text = chat(messages)

print(text)

text = chat(messages,stop_sequences=["for"])

print(text)


messages = []
add_user_message_ollama(messages, "Count from 1 to 10")

chat(messages, stop_sequences=["5", "3, 4"])


# generate json
messages = []
add_user_message_ollama(messages, "Generate a very short event bridge rule as json")
add_assistant_message_manual_ollama(messages, "```json")

text = chat(messages, stop_sequences=["```"])
# text = chat(messages)
print(text.get("content"))


#Structured data exercise
prompt = """Generate three different sample AWS CLI commands. Each should be very short."""
messages = []
add_user_message_ollama(messages, prompt)
add_assistant_message_manual_ollama(messages, "These three commands are listed below:")
text = chat(messages, stop_sequences=["`"])

print(text.get("content"))


