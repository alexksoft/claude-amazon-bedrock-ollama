import requests

url = "http://192.168.0.101:11434/api/generate"

payload = {
    "model": "qwen3-coder-next:latest",
    "prompt": "what is 1+1",
    "stream": False,
    "options": {
        "temperature": 0.1,
        "num_predict": 20
    }
}

print("Sending request...")

try:
    response = requests.post(url, json=payload, timeout=60)
    print("Status:", response.status_code)
    print("Raw:", response.text)

    data = response.json()
    print("Answer:", data.get("response"))

except requests.exceptions.Timeout:
    print("Timeout: Ollama did not answer in 60 seconds.")

except Exception as e:
    print("Error:", e)