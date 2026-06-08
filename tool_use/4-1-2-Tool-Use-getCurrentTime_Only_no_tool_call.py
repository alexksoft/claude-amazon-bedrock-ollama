import json
import time
import requests
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime, timedelta

url = "http://192.168.0.101:11434/api/chat"
# model_id = "qwen3-coder-next:latest"
# model_id = "qwen3.6:latest"
# model_id = "deepseek-coder:6.7b"
# model_id = "gemma4:e4b"
# model_id = "qwen2.5:7b-instruct-q4_K_M"
# model_id = "qwen2.5:32b"
# model_id = "llama3.3"
# model_id = "gemma4:e4b"
model_id = "gemma4:e2b"
# model_id = "gemma4:26b"
# model_id = "gemma2:2b"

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

        data = response.json()
        message = data.get("message", {})
        if not message.get("content") and message.get("thinking"):
            message["content"] = message["thinking"]
        return message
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

def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    return datetime.now().strftime(date_format)

get_current_datetime_schema_antrop = {
    "toolSpec": {
        "name": "get_current_datetime",
        "description": "Retrieves the current date and time formatted according to the specified format string. This tool returns the system's current local date and time as a formatted string. It should be used when the user needs to know the current date, time, or both in a specific format. The tool uses Python's datetime.now() function internally, so it will reflect the server's local time zone settings. This tool does not support retrieving dates or times for different time zones or historical/future dates.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "date_format": {
                        "type": "string",
                        "description": "A string that specifies the format of the returned date and time, using Python's strftime format codes. For example, '%Y-%m-%d' returns only the date as '2025-04-02', '%H:%M:%S' returns only the time as '14:30:45', and the default '%Y-%m-%d %H:%M:%S' returns both as '2025-04-02 14:30:45'. Use format codes like %Y (4-digit year), %m (month), %d (day), %H (hour), %M (minute), and %S (second) to customize the output format.",
                    }
                },
            },
        },
    }
}

get_current_datetime_schema_ollama = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Retrieves the current date and time formatted according to the specified format string. This tool returns the system's current local date and time as a formatted string. It should be used when the user needs to know the current date, time, or both in a specific format. The tool uses Python's datetime.now() function internally, so it will reflect the server's local time zone settings. This tool does not support retrieving dates or times for different time zones or historical/future dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_format": {
                        "type": "string"
                    }
                }
            }
        }
    }
]

available_tools = {
    "get_current_datetime": get_current_datetime
}

# -------- usage AFTER --------
print(get_current_datetime())

messages = []
add_user_message_ollama(messages, "What is 1+1?")
response = chat(messages, tools=get_current_datetime_schema_ollama)
print("--------------------------------------------------------------")
print("Initial response:", response)
print("-------Structured---------------------------------------------")
print_json_object(response)
print("--------------------------------------------------------------")
tool_calls = response.get("tool_calls", [])
if tool_calls:
    add_assistant_message_returned_ollama(messages, response)
    for tool_call in tool_calls:
        fn = tool_call["function"]
        args = fn.get("arguments", {})
        # result = get_current_datetime(**args)
        fn_name = fn["name"]
        tool_function = available_tools.get(fn_name)

        if not tool_function:
            print(f"Unknown tool: {fn_name}")
            continue
        try:
            # execute selected tool
            result = tool_function(**args)

            print(f"Tool called: {fn['name']}({args}) => {result}")
            # messages.append({"role": "tool", "content": result})
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "name": fn_name,
                "content": result
            })
        except Exception as e:
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "name": fn_name,
                "content": f"ERROR: {str(e)}"
            })
    final = chat(messages, tools=get_current_datetime_schema_ollama)
    print("-------Messages at the end---------------------------------------------")
    print(messages)
    print_messages_array(messages)
    print("-------End messages at the end---------------------------------------------")
    print(final.get("content", ""))
    print("-------Final JSON---------------------------------------------")
    print_json_object(final)
else:
    print("No tool calls in response.")
    print(response.get("content", ""))


