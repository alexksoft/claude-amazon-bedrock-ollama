# Helper functions
import json
import time
import requests
import re
import ast
from IPython.core.magics import execution
from statistics import mean
from datetime import datetime

import concurrent.futures
from textwrap import dedent
from prompt_evaluator import PromptEvaluator


url = "http://192.168.0.101:11434/api/chat"
# model_id = "qwen3-coder-next:latest"
# model_id = "qwen3.6:latest"
model_id = "qwen2.5:7b-instruct-q4_K_M"
# model_id = "gemma2:2b"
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
            "num_predict": 8000
            # ,"num_ctx": 2048
            # ,"stop": stop_sequences - added later programmatically
        }
    }
    
    if system:
        params["system"] = [{"text": system}]
        
    if stop_sequences:
        params["options"]["stop"] = stop_sequences
            
    try:   
        print("params:", params)
        response = requests.post(url, json=params, timeout=9000)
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

# def clean_json(text):
#     print("clean_json input:", text)
#     print("clean_json input - enddddddddddddddddddd:")
#     # return text
#     # extract first JSON object or array
#     match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', text)
#     if match:
#         text = match.group(1)
#     text = re.sub(r'//[^\n]*', '', text)        # remove // comments
#     text = re.sub(r',\s*([}\]])', r'\1', text)  # remove trailing commas
#     text = re.sub(r':\s*string\[\]', ': []', text)  # fix string[] type hints
#     text = re.sub(r':\s*number\b', ': 0', text)     # fix number type hints
#     text = re.sub(r':\s*string\b', ': ""', text)    # fix string type hints
#     return text.strip()
#
# def print_json_string_object(json_string):
#     data = json.loads(json_string)  # string → dict/list
#     print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))
#
# def print_json_string_list(data):
#     for item in data:
#         if "output" in item and "content" in item["output"]:
#             item["output"]["content"] = item["output"]["content"].strip()
#
#     print(json.dumps(data, indent=2, ensure_ascii=False).replace("\\n", "\n"))
#
#





    
# Define and run the prompt you want to evaluate, returning the raw model output
# This function is executed once for each test case
def run_prompt(prompt_inputs):
    print("prompt inputs:",prompt_inputs)
    prompt = f"""
    Generate a one-day meal plan for an athlete that meets their dietary restrictions.

    <athlete_information> 
    - Height: {prompt_inputs["height"]} 
    - Weight: {prompt_inputs["weight"]} 
    - Goal: {prompt_inputs["goal"]} 
    - Dietary restrictions: {prompt_inputs["restrictions"]} 
    </athlete_information>

    Guidelines:
    1. Include accurate daily calorie amount
    2. Show protein, fat, and carb amounts
    3. Specify when to eat each meal
    4. Use only foods that fit restrictions
    5. List all portion sizes in grams
    6. Keep budget-friendly if mentioned

    Here is an example with a sample input and an ideal output:
    <sample_input>
    height: 170
    weight: 70
    goal: Maintain fitness and improve cholesterol levels
    restrictions: High cholesterol
    </sample_input>
    <ideal_output>
    Here is a one-day meal plan for an athlete aiming to maintain fitness and improve cholesterol levels:

    *   **Calorie Target:** Approximately 2500 calories
    *   **Macronutrient Breakdown:** Protein (140g), Fat (70g), Carbs (340g)

    **Meal Plan:**

    *   **Breakfast (7:00 AM):** Oatmeal (80g dry weight) with berries (100g) and walnuts (15g). Skim milk (240g).
        *   Protein: 15g, Fat: 15g, Carbs: 60g
    *   **Mid-Morning Snack (10:00 AM):** Apple (150g) with almond butter (30g).
        *   Protein: 7g, Fat: 18g, Carbs: 25g
    *   **Lunch (1:00 PM):** Grilled chicken breast (120g) salad with mixed greens (150g), cucumber (50g), tomato (50g), and a light vinaigrette dressing (30g). Whole wheat bread (60g).
        *   Protein: 40g, Fat: 15g, Carbs: 70g
    *   **Afternoon Snack (4:00 PM):** Greek yogurt (170g, non-fat) with a banana (120g).
        *   Protein: 20g, Fat: 0g, Carbs: 40g
    *   **Dinner (7:00 PM):** Baked salmon (140g) with steamed broccoli (200g) and quinoa (75g dry weight).
        *   Protein: 40g, Fat: 20g, Carbs: 80g
    *   **Evening Snack (9:00 PM):** Small handful of almonds (20g).
        *   Protein: 8g, Fat: 12g, Carbs: 15g

    This meal plan prioritizes lean protein sources, whole grains, fruits, and vegetables, while limiting saturated and trans fats to support healthy cholesterol levels.
    </ideal_output>
    This example meal plan is well-structured, provides detailed information on food choices and quantities, and aligns with the athlete's goals and restrictions.
    """

    messages = []
    add_user_message_ollama(messages, prompt)
    chat_response = chat(messages)
    print("prompt inputs chat response:", chat_response)
    return chat_response.get("content", "") if chat_response else ""


# -------- usage AFTER --------
# currtime = str(time.time())
currtime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

dataset_file_with_time = "3-1-1-dataset-" + currtime + ".json"
json_output_file_time = "3-1-1-output-" + currtime + ".json"
html_output_file_time = "3-1-1-output-" + currtime + ".html"

_start = time.time()

    
# Create an instance of PromptEvaluator
evaluator = PromptEvaluator(
    chat_fn=chat,
    add_user_message_fn=add_user_message_ollama,
    add_assistant_message_fn=add_assistant_message_manual_ollama,
    max_concurrent_tasks=1,
)



dataset = evaluator.generate_dataset(
    # Describe the purpose or goal of the prompt you're trying to test
    task_description="Write a compact, concise 1 day meal plan for a single athlete",
    # Describe the different inputs that your prompt requires
    prompt_inputs_spec={
        "height": "Athlete's height in cm",
        "weight": "Athlete's weight in kg",
        "goal": "Goal of the athlete",
        "restrictions": "Dietary restrictions of the athlete",
    },
    # Where to write the generated dataset
    output_file=dataset_file_with_time,
    # Number of test cases to generate (recommend keeping this low if you're getting rate limit errors)
    num_cases=3,
)



results = evaluator.run_evaluation(
    run_prompt_function=run_prompt,
    dataset_file=dataset_file_with_time,
    extra_criteria="""
    The output should include:
    - Daily caloric total
    - Macronutrient breakdown
    - Meals with exact foods, portions, and timing
    """,
    json_output_file=json_output_file_time,
    html_output_file=html_output_file_time,
)

print(f"Total time: {time.time() - _start:.1f}s")


# with open("2-1-1-dataset.json", "r") as f:
#     dataset = json.load(f)
#
# results = run_eval(dataset)
# print_json_string_list(results)

# dataset = generate_dataset()
# with open("2-1-1-dataset-" + str(time.time()) + ".json", "w") as f:
#     json.dump(dataset, f, indent=2)
# print(dataset)
