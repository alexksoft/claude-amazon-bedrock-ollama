import requests
import base64


url = "http://192.168.0.101:11434/api/chat"

# Supported Vision models
# These are known multimodal models. Vision works ONLY with multimodal models.
# model_id = "llava"
# model_id = "llava:13b"
model_id = "qwen2.5vl"
# model_id = "moondream" #1.8Gb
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

# -------- usage --------
# Fire risk assessment prompt
# prompt = """
# Analyze the attached satellite image of a property with these specific steps:
#
# 1. Residence identification. Locate the primary residence on the property by looking for:
#    - The largest roofed structure
#    - Typical residential features (driveway connection, regular geometry)
#    - Distinction from other structures (garages, sheds, pools)
#    Describe the residence's location relative to property boundaries and other features.
#
# 2. Tree density analysis. Examine the overall distribution and density of trees on the property:
#    - Identify areas where trees are closely packed together
#    - Assess the spacing between tree canopies (isolated, clustered, or continuous)
#    - Evaluate whether fire could easily spread from tree to tree based on proximity
#    - Note any particularly dense wooded areas in relation to the main residence
#
# 3. Access assessment. Evaluate emergency vehicle access to the primary residence:
#    - Identify clear paths, roads, or driveways leading to or from the main structure
#    - Assess whether access routes are wide enough for emergency vehicles
#    - Note any potential obstructions (gates, narrow passages, overhanging vegetation)
#    - Consider if multiple access points exist or if there is only a single entry/exit route
#
# 4. Roof overhang analysis. Examine tree branches in relation to the main residence:
#    - Identify any trees whose canopy extends directly over any portion of the roof
#    - Estimate the percentage of roof covered by overhanging branches (0-25%, 25-50%, 50-75%, 75-100%)
#    - Note particularly dense areas of overhang or contact points between branches and structure
#    - Assess proximity of branches to chimneys, vents, or other roof openings if visible
#
# 5. Fire risk rating. Based on your analysis, assign a Fire Risk Rating from 1-4:
#    - Rating 1 (Low Risk): Well-spaced trees with no canopy continuity, clear access routes, no branches overhanging the roof
#    - Rating 2 (Moderate Risk): Some clustered trees but with breaks in continuity, adequate access routes, minimal roof overhang (<25%)
#    - Rating 3 (High Risk): Densely packed trees with connected canopies, limited or narrow access routes, significant roof overhang (25-50%)
#    - Rating 4 (Severe Risk): Continuous tree canopy coverage across property, restricted or obstructed access routes, extensive roof overhang (>50%)
#
# For each item above (1-5), write one sentence summarizing your findings, with your final response being the numeric Fire Risk Rating (1-4) with a brief justification.
# """
prompt = """
Analyze this satellite image.

1. Describe the house location.
2. Describe tree density near the house.
3. Describe emergency vehicle access.
4. Describe trees overhanging the roof.
5. Give fire risk rating from 1-4 with short explanation.
"""

# with open("./images/prop3.png", "rb") as f:
#     image_bytes = f.read()

with open("./images/prop3.png", "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode("utf-8")

messages = []

# add_user_message(
#     messages,
#     [
#         {"image": {"format": "png", "source": {"bytes": image_bytes}}},
#         {"text": prompt},
#     ],
# )

messages.append({
        "role": "user",
        "content": prompt,
        "images": [image_base64]
    })

response = chat(messages)

print(response["message"])
