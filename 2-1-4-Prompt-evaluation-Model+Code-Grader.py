import json
import time
import requests
import re
import ast
from IPython.core.magics import execution
from statistics import mean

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

def run_prompt(test_case):
    """Merges the prompt and test case input, then returns the result"""
    prompt = f"""
Please solve the following task:

{test_case["task"]}

* Respond only with Python, JSON, or a plain Regex
* Do not add any comments or commentary or explanation
"""

    system_prompt = "You are an experienced AWS engineer with a hyper focus on addressing corner cases"

    messages = []
    add_user_message_ollama(messages, prompt)
    add_assistant_message_manual_ollama(messages, "```code")
    output = chat(messages, system=system_prompt, stop_sequences=["```"])
    return output

def grade_by_model(test_case, output):
    eval_prompt = f"""
You are an expert AWS code reviewer. Your task is to evaluate the following AI-generated solution.

Original Task:
<task>
{test_case["task"]}
</task>

Solution to Evaluate:
<solution>
{output}
</solution>

Criteria you should use to evaluate the solution:
<criteria>
{test_case["solution_criteria"]}
</criteria>

Output Format
Provide your evaluation as a structured JSON object with the following fields, in this specific order:
- "strengths": An array of 1-3 key strengths
- "weaknesses": An array of 1-3 key areas for improvement
- "reasoning": A concise explanation of your overall assessment
- "score": A number between 1-10

Respond with JSON. Keep your response concise and direct.
Example response shape:
{{
    "strengths": string[],
    "weaknesses": string[],
    "reasoning": string,
    "score": number
}}
    """

    messages = []
    add_user_message_ollama(messages, eval_prompt)
    add_assistant_message_manual_ollama(messages, "```json")
    eval_text = chat(messages, stop_sequences=["```"])

    print("eval_text:", eval_text.get("content", {}))
    return json.loads(eval_text.get("content", {}))
    # return eval_text.get("content", {})

def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0


def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0


def validate_regex(text):
    print("validate_regex:", text)
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0


def grade_syntax(response, test_case):
    format = test_case["format"]
    if format == "json":
        return validate_json(response)
    elif format == "python":
        return validate_python(response)
    else:
        return validate_regex(response)



def run_test_case(test_case):
    """Calls run_prompt, then grades the result"""
    output = run_prompt(test_case)

    model_grade = grade_by_model(test_case, output.get("content"))
    print("model_grade:", model_grade)
    model_score = model_grade["score"]
    reasoning = model_grade["reasoning"]
    
    syntax_score = grade_syntax(output.get("content"), test_case)
    
    score = (model_score + syntax_score) / 2
    # score = 10
    return {
        "output": output,
        "test_case": test_case,
        "score": score,
        "reasoning": reasoning
    }
    
def run_eval(dataset):
    """Loads the dataset and calls run_test_case with each case"""
    results = []

    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)

    average_score = mean([result["score"] for result in results])
    print(f"Average score: {average_score}")

    return results

def print_json_string_object(json_string):
    data = json.loads(json_string)  # string → dict/list
    print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))
    
def print_json_string_list(data):
    for item in data:
        if "output" in item and "content" in item["output"]:
            item["output"]["content"] = item["output"]["content"].strip()

    print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))
    


# -------- usage AFTER --------
with open("2-1-1-dataset.json", "r") as f:
    dataset = json.load(f)

results = run_eval(dataset)
print_json_string_list(results)

# dataset = generate_dataset()
# with open("2-1-1-dataset-" + str(time.time()) + ".json", "w") as f:
#     json.dump(dataset, f, indent=2)
# print(dataset)
