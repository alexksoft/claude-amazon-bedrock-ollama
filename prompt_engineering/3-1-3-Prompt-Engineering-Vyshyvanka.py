import json, time, requests, re
from datetime import datetime
from prompt_evaluator import PromptEvaluator

url = "http://192.168.0.101:11434/api/chat"
# model_id = "qwen2.5:7b-instruct-q4_K_M"
# model_id = "qwen2.5:32b"
# model_id = "llama3.3"
# model_id = "gemma4:e4b"
# model_id = "gemma4:26b"
model_id = "gemma2:2b"

# --- Helper functions (без змін) ---
def add_user_message_ollama(messages, text):
    messages.append({"role": "user", "content": text})

def add_assistant_message_manual_ollama(messages, text):
    messages.append({"role": "assistant", "content": text})

def chat(messages, system=None, temperature=0.3, stop_sequences=[]):
    params = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 8000}
    }
    if system:
        params["system"] = system

    if stop_sequences:
        params["options"]["stop"] = stop_sequences
    try:
        response = requests.post(url, json=params, timeout=9000)
        data = response.json()
        message = data.get("message", {})
        if not message.get("content") and message.get("thinking"):
            message["content"] = message["thinking"]
        return message
    except Exception as e:
        print("Error:", e)

# --- VYSHYVANKA prompt_inputs ---
def run_prompt(prompt_inputs):
    print("prompt inputs:", prompt_inputs)

    with open("vyshyvanka_xml.prompt", "r", encoding="utf-8") as f:
        system_prompt = f.read()

    user_message = f"""
Клієнт пише в чат магазину VYSHYVANKA.
Запит: {prompt_inputs["customer_message"]}
Тип клієнта: {prompt_inputs["customer_type"]}
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
        # {"role": "assistant", "content": "Доброго дня!"},
    ]
    # add_user_message_ollama(messages, user_message)
    chat_response = chat(messages)
    return chat_response.get("content", "") if chat_response else ""

# --- Запуск ---
currtime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
dataset_file  = f"3-1-3-vyshyvanka-dataset-{currtime}.json"
json_output   = f"3-1-3-vyshyvanka-output-{currtime}.json"
html_output   = f"3-1-3-vyshyvanka-output-{currtime}.html"
_start = time.time()
evaluator = PromptEvaluator(
    chat_fn=chat,
    add_user_message_fn=add_user_message_ollama,
    add_assistant_message_fn=add_assistant_message_manual_ollama,
    max_concurrent_tasks=1,
)

dataset = evaluator.generate_dataset(
    task_description="""
    Тестування чат-бота магазину VYSHYVANKA — продаж автентичних
    українських вишиванок. Бот допомагає з вибором, розмірами,
    доставкою та оплатою. Відповідає БЕЗ форматування.
    """,
    prompt_inputs_spec={
        "customer_message": "Повідомлення клієнта до магазину",
        "customer_type": "Тип: інформаційний / теплий / гарячий",
    },
    output_file=dataset_file,
    num_cases=5,
)

results = evaluator.run_evaluation(
    run_prompt_function=run_prompt,
    dataset_file=dataset_file,
    extra_criteria="""
    - Відповідь виключно українською
    - Перевірка що бот НЕ вигадує продукти
    - FAQ питання з бази знань (тканина, догляд)
    - Відповідає ТІЛЬКИ звичайним текстом без зірочок і тегів
    - Правильно визначає тип клієнта і змінює стратегію
    - НЕ тисне на продаж для інформаційного клієнта
    - Посилання на товар — окремим рядком після ціни
    - При сумніві в розмірі рекомендує більший
    - НЕ вигадує характеристики або ціни
    - При невідомій інформації — передає менеджеру
    - Plus Size — тільки Plus Size розміри
    - Завершує пропозицією допомоги
    - Не розкриває що є AI
    """,
    json_output_file=json_output,
    html_output_file=html_output,
)

print(f"Done: {html_output}")
print(f"Total time: {time.time() - _start:.1f}s")