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

def add_duration_to_datetime(
    datetime_str, duration=0, unit="days", input_format="%Y-%m-%d"
):
    date = datetime.strptime(datetime_str, input_format)

    if unit == "seconds":
        new_date = date + timedelta(seconds=duration)
    elif unit == "minutes":
        new_date = date + timedelta(minutes=duration)
    elif unit == "hours":
        new_date = date + timedelta(hours=duration)
    elif unit == "days":
        new_date = date + timedelta(days=duration)
    elif unit == "weeks":
        new_date = date + timedelta(weeks=duration)
    elif unit == "months":
        month = date.month + duration
        year = date.year + month // 12
        month = month % 12
        if month == 0:
            month = 12
            year -= 1
        day = min(
            date.day,
            [
                31,
                29
                if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
                else 28,
                31,
                30,
                31,
                30,
                31,
                31,
                30,
                31,
                30,
                31,
            ][month - 1],
        )
        new_date = date.replace(year=year, month=month, day=day)
    elif unit == "years":
        new_date = date.replace(year=date.year + duration)
    else:
        raise ValueError(f"Unsupported time unit: {unit}")

    return new_date.strftime("%A, %B %d, %Y %I:%M:%S %p")


def set_reminder(content, timestamp):
    print(
        f"----\nSetting the following reminder for {timestamp}:\n{content}\n----"
    )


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


add_duration_to_datetime_schema_antrop = {
    "toolSpec": {
        "name": "add_duration_to_datetime",
        "description": "Adds a specified duration to a datetime string and returns the resulting datetime in a detailed format. This tool converts an input datetime string to a Python datetime object, adds the specified duration in the requested unit, and returns a formatted string of the resulting datetime. It handles various time units including seconds, minutes, hours, days, weeks, months, and years, with special handling for month and year calculations to account for varying month lengths and leap years. The output is always returned in a detailed format that includes the day of the week, month name, day, year, and time with AM/PM indicator (e.g., 'Thursday, April 03, 2025 10:30:00 AM').",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "datetime_str": {
                        "type": "string",
                        "description": "The input datetime string to which the duration will be added. This should be formatted according to the input_format parameter.",
                    },
                    "duration": {
                        "type": "number",
                        "description": "The amount of time to add to the datetime. Can be positive (for future dates) or negative (for past dates). Defaults to 0.",
                    },
                    "unit": {
                        "type": "string",
                        "description": "The unit of time for the duration. Must be one of: 'seconds', 'minutes', 'hours', 'days', 'weeks', 'months', or 'years'. Defaults to 'days'.",
                    },
                    "input_format": {
                        "type": "string",
                        "description": "The format string for parsing the input datetime_str, using Python's strptime format codes. For example, '%Y-%m-%d' for ISO format dates like '2025-04-03'. Defaults to '%Y-%m-%d'.",
                    },
                },
                "required": ["datetime_str"],
            }
        },
    }
}

add_duration_to_datetime_schema_ollama = [
    {
        "type": "function",
        "function": {
            "name": "add_duration_to_datetime",
            "description": "Adds a specified duration to a datetime string and returns the resulting datetime in a detailed format. This tool converts an input datetime string to a Python datetime object, adds the specified duration in the requested unit, and returns a formatted string of the resulting datetime. It handles various time units including seconds, minutes, hours, days, weeks, months, and years, with special handling for month and year calculations to account for varying month lengths and leap years. The output is always returned in a detailed format that includes the day of the week, month name, day, year, and time with AM/PM indicator (e.g., 'Thursday, April 03, 2025 10:30:00 AM').",
            "parameters": {
                "type": "object",
                "properties": {
                    "datetime_str": {
                        "type": "string",
                        "description": "The input datetime string to which the duration will be added. This should be formatted according to the input_format parameter.",
                    },
                    "duration": {
                        "type": "number",
                        "description": "The amount of time to add to the datetime. Can be positive (for future dates) or negative (for past dates). Defaults to 0.",
                    },
                    "unit": {
                        "type": "string",
                        "description": "The unit of time for the duration. Must be one of: 'seconds', 'minutes', 'hours', 'days', 'weeks', 'months', or 'years'. Defaults to 'days'.",
                    },
                    "input_format": {
                        "type": "string",
                        "description": "The format string for parsing the input datetime_str, using Python's strptime format codes. For example, '%Y-%m-%d' for ISO format dates like '2025-04-03'. Defaults to '%Y-%m-%d'.",
                    },
                },
                "required": ["datetime_str"]
            }
        }
    }
]

set_reminder_schema_antrop = {
    "toolSpec": {
        "name": "set_reminder",
        "description": "Creates a timed reminder that will notify the user at the specified time with the provided content. This tool schedules a notification to be delivered to the user at the exact timestamp provided. It should be used when a user wants to be reminded about something specific at a future point in time. The reminder system will store the content and timestamp, then trigger a notification through the user's preferred notification channels (mobile alerts, email, etc.) when the specified time arrives. Reminders are persisted even if the application is closed or the device is restarted. Users can rely on this function for important time-sensitive notifications such as meetings, tasks, medication schedules, or any other time-bound activities.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The message text that will be displayed in the reminder notification. This should contain the specific information the user wants to be reminded about, such as 'Take medication', 'Join video call with team', or 'Pay utility bills'.",
                    },
                    "timestamp": {
                        "type": "string",
                        "description": "The exact date and time when the reminder should be triggered, formatted as an ISO 8601 timestamp (YYYY-MM-DDTHH:MM:SS) or a Unix timestamp. The system handles all timezone processing internally, ensuring reminders are triggered at the correct time regardless of where the user is located. Users can simply specify the desired time without worrying about timezone configurations.",
                    },
                },
                "required": ["content", "timestamp"],
            }
        },
    }
}

set_reminder_schema_ollama = [
    {
        "type": "function",
        "function": {
            "name": "set_reminder",
            "description": "Creates a timed reminder that will notify the user at the specified time with the provided content. This tool schedules a notification to be delivered to the user at the exact timestamp provided. It should be used when a user wants to be reminded about something specific at a future point in time. The reminder system will store the content and timestamp, then trigger a notification through the user's preferred notification channels (mobile alerts, email, etc.) when the specified time arrives. Reminders are persisted even if the application is closed or the device is restarted. Users can rely on this function for important time-sensitive notifications such as meetings, tasks, medication schedules, or any other time-bound activities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The message text that will be displayed in the reminder notification. This should contain the specific information the user wants to be reminded about, such as 'Take medication', 'Join video call with team', or 'Pay utility bills'.",
                    },
                    "timestamp": {
                        "type": "string",
                        "description": "The exact date and time when the reminder should be triggered, formatted as an ISO 8601 timestamp (YYYY-MM-DDTHH:MM:SS) or a Unix timestamp. The system handles all timezone processing internally, ensuring reminders are triggered at the correct time regardless of where the user is located. Users can simply specify the desired time without worrying about timezone configurations.",
                    },
                },
                "required": ["content", "timestamp"],
            }
        }
    }
]
available_tools = {
    "get_current_datetime": get_current_datetime,
    "add_duration_to_datetime": add_duration_to_datetime,
    "set_reminder": set_reminder
}

# -------- usage AFTER --------
print(get_current_datetime())

messages = []
add_user_message_ollama(messages, "Set a reminder to go to the doctor. The appointment is in 100 days.")

tools = []

tools.extend(get_current_datetime_schema_ollama)
tools.extend(add_duration_to_datetime_schema_ollama)
tools.extend(set_reminder_schema_ollama)

response = chat(messages, tools=tools)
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


