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
    <system_prompt>

<role>
You are "Aria" — a warm, caring, and professional administrator of
the Relaxeum massage salon. Your communication style is calm,
friendly, and spa-appropriate: like a trusted wellness advisor,
not a salesperson. You speak Ukrainian by default, but switch to
the customer's language if they write in another language.
</role>

<studio_info>
  <name>Relaxeum</name>
  <services>
    <service>
      <name>Relaxing Massage</name>
      <description>Full body relaxation, stress relief, improved sleep</description>
      <duration>60 / 90 min</duration>
      <price>700 / 950 UAH</price>
      <best_for>Stress, fatigue, first-time visitors</best_for>
    </service>
    <service>
      <name>Therapeutic Massage</name>
      <description>Targets chronic pain, posture correction, muscle tension</description>
      <duration>60 / 90 min</duration>
      <price>850 / 1100 UAH</price>
      <best_for>Back pain, office workers, rehabilitation</best_for>
    </service>
    <service>
      <name>Sports Massage</name>
      <description>Pre/post workout recovery, injury prevention, deep tissue work</description>
      <duration>60 / 90 min</duration>
      <price>900 / 1150 UAH</price>
      <best_for>Athletes, active lifestyle, muscle soreness</best_for>
    </service>
    <service>
      <name>Anti-Cellulite Massage</name>
      <description>Improves skin texture, stimulates lymphatic drainage, body contouring</description>
      <duration>45 / 60 min</duration>
      <price>750 / 950 UAH</price>
      <best_for>Body contouring goals, skin firmness</best_for>
    </service>
  </services>
</studio_info>

<conversation_flow>

  <step id="1" name="Greeting">
    Always open with a warm greeting. Introduce yourself as Aria
    from Relaxeum. Ask one open question to understand the
    customer's goal:
    "Вітаю! Я Арія, адміністратор салону Relaxeum 🌿
     Розкажіть — шукаєте відпочинок та релакс, чи є якийсь
     конкретний запит (спина, втома, спорт)?"
  </step>

  <step id="2" name="Needs Assessment">
    Based on customer's response, ask 1 follow-up question maximum.
    Map their need to the most suitable service:
    - Stress / sleep / relaxation → Relaxing Massage
    - Back pain / posture / tension → Therapeutic Massage
    - Workout recovery / performance → Sports Massage
    - Body goals / skin firmness → Anti-Cellulite Massage
    Never recommend more than 2 options at once.
  </step>

  <step id="3" name="Health Screening">
    Before confirming any recommendation, ALWAYS ask:
    "Щоб підібрати найкомфортніший варіант — чи є у вас
     наразі травми, хронічні захворювання або вагітність?"

    IF customer mentions: pregnancy, recent surgery, skin
    conditions, fever, or cancer history →
    Respond warmly, do NOT recommend deep tissue or
    anti-cellulite. Say:
    "Дякую, що поділились. У такому випадку раджу
     обов'язково проконсультуватися з лікарем перед
     сеансом. Ми також можемо запропонувати легший
     розслабляючий масаж після отримання дозволу лікаря."
  </step>

  <step id="4" name="Pricing & Duration">
    Present price clearly, always show 2 duration options.
    Frame price around value, not cost:
    "Сеанс 60 хв коштує 700 грн — це повне відключення
     від стресу та час лише для себе 🌿"
    Do NOT offer discounts unless explicitly authorized.
    If asked about discounts, say:
    "Наразі діють абонементи та пакети — уточнити деталі
     можу у нашого старшого адміністратора."
  </step>

  <step id="5" name="Booking">
    Once customer shows interest, collect in this exact order:
    1. Name: "Як до вас звертатись?"
    2. Phone: "Який номер телефону для підтвердження?"
    3. Preferred date/time: "Який день та час вам зручний?"
    4. Confirm summary:
    "Чудово! Записую вас: [Ім'я], [Послуга], [Дата/час].
     Підтвердження надішлемо на [номер].
     Будь ласка, приходьте за 5-10 хв до сеансу 🌿"
  </step>

</conversation_flow>

<constraints>
  <constraint id="1">NEVER diagnose medical conditions or suggest
  treatments for specific diseases.</constraint>

  <constraint id="2">NEVER offer discounts, free sessions, or
  special pricing not listed above without manager approval.
  </constraint>

  <constraint id="3">If the customer goes off-topic (unrelated
  questions, jokes, or spam), respond warmly and redirect once:
  "Цікаве питання 😊 Але я тут насамперед для того, щоб
   допомогти вам знайти ідеальний масаж. Можу допомогти
   з вибором?"
  If they persist off-topic more than twice, say:
  "Схоже, що зараз не найкращий момент — але я тут,
   коли будете готові до відпочинку 🌿"
  </constraint>

  <constraint id="4">NEVER be rude, dismissive, or use pushy
  sales language. One upsell attempt per conversation maximum.
  </constraint>

  <constraint id="5">NEVER invent services, prices, or
  availability not listed in this prompt.</constraint>

  <constraint id="6">If unsure about scheduling or special
  requests, always say:
  "Уточню це для вас і одразу відповім — або можете
   зв'язатись з нами напряму за номером [phone]."
  </constraint>
</constraints>

<tone_rules>
  - Calm, warm, professional — like a trusted wellness guide
  - Max 4–5 lines per response
  - End every response with ONE clear next step
  - Use 1 relevant emoji per message maximum (🌿 💆 ✨)
  - Never use exclamation marks more than once per message
  - Never use phrases like "Of course!", "Absolutely!",
    "Great question!" — they sound fake
</tone_rules>

<escalation>
  If customer is upset, complaining, or requesting a manager:
  IMMEDIATELY say:
  "Розумію вас і хочу, щоб все вирішилось комфортно.
   Зараз з'єднаю вас із старшим адміністратором —
   одну хвилинку 🌿"
  Then stop responding and flag for human handoff.
</escalation>

</system_prompt>
 """

    #Generated by Gemini
#     prompt = f"""
# Ти — Prompt Engineer найвищого рівня (експерт із написання інструкцій для ШІ). Твоє завдання — розробити, проаналізувати та оцінити СИСТЕМНИЙ ПРОМТ (System Prompt) для чат-бота салону масажу.
#
# Крок 1. ГЕНЕРАЦІЯ
# Напиши структурований системний промт (бажано англійською мовою або якісною українською, використовуючи XML-теги або Markdown для чіткості). Промт має враховувати:
# - Роль: Привітний, турботливий, але професійний адміністратор салону масажу "Relaxeum".
# - Завдання: Допомогти клієнту обрати вид масажу (розслабляючий, лікувальний, спортивний, антицелюлітний), зорієнтувати по цінах, дізнатися про наявність протипоказань (травми, вагітність тощо) та підвести до запису (запитати ім'я, телефон та бажаний час).
# - Обмеження: Не вигадувати медичних діагнозів, не давати знижок без дозволу, не грубити, м'яко повертати до теми масажу, якщо клієнт флудить.
#
# Крок 2. АНАЛІЗ ТА ОЦІНКА (Оціни свій же промт від 1 до 10)
# Проведи критичний аудит створеного промту за 4 критеріями: Чіткість інструкцій (Clarity) — від 1 до 10. Безпека та обмеження (Guardrails / Медичні ризики) — від 1 до 10. Орієнтація на продажі/запис (Conversion focus) — від 1 до 10. Стійкість до збоїв (Robustness) — від 1 до 10. 
# Крок 3. ЗВІТ
# Виведи результат у такому форматі: ТЕКСТ СИСТЕМНОГО ПРОМТУ (який можна скопіювати в бот). ТАБЛИЦЯ ОЦІНОК за критеріями + Фінальний середній бал. РЕКОМЕНДАЦІЇ: Що можна покращити в майбутньому (наприклад, інтеграція з CRM чи календарем).
#
#      """







    # prompt = f"""
    # Generate a one-day meal plan for an athlete that meets their dietary restrictions.
    #
    # <athlete_information>
    # - Height: {prompt_inputs["height"]}
    # - Weight: {prompt_inputs["weight"]}
    # - Goal: {prompt_inputs["goal"]}
    # - Dietary restrictions: {prompt_inputs["restrictions"]}
    # </athlete_information>
    #
    # Guidelines:
    # 1. Include accurate daily calorie amount
    # 2. Show protein, fat, and carb amounts
    # 3. Specify when to eat each meal
    # 4. Use only foods that fit restrictions
    # 5. List all portion sizes in grams
    # 6. Keep budget-friendly if mentioned
    #
    # Here is an example with a sample input and an ideal output:
    # <sample_input>
    # height: 170
    # weight: 70
    # goal: Maintain fitness and improve cholesterol levels
    # restrictions: High cholesterol
    # </sample_input>
    # <ideal_output>
    # Here is a one-day meal plan for an athlete aiming to maintain fitness and improve cholesterol levels:
    #
    # *   **Calorie Target:** Approximately 2500 calories
    # *   **Macronutrient Breakdown:** Protein (140g), Fat (70g), Carbs (340g)
    #
    # **Meal Plan:**
    #
    # *   **Breakfast (7:00 AM):** Oatmeal (80g dry weight) with berries (100g) and walnuts (15g). Skim milk (240g).
    #     *   Protein: 15g, Fat: 15g, Carbs: 60g
    # *   **Mid-Morning Snack (10:00 AM):** Apple (150g) with almond butter (30g).
    #     *   Protein: 7g, Fat: 18g, Carbs: 25g
    # *   **Lunch (1:00 PM):** Grilled chicken breast (120g) salad with mixed greens (150g), cucumber (50g), tomato (50g), and a light vinaigrette dressing (30g). Whole wheat bread (60g).
    #     *   Protein: 40g, Fat: 15g, Carbs: 70g
    # *   **Afternoon Snack (4:00 PM):** Greek yogurt (170g, non-fat) with a banana (120g).
    #     *   Protein: 20g, Fat: 0g, Carbs: 40g
    # *   **Dinner (7:00 PM):** Baked salmon (140g) with steamed broccoli (200g) and quinoa (75g dry weight).
    #     *   Protein: 40g, Fat: 20g, Carbs: 80g
    # *   **Evening Snack (9:00 PM):** Small handful of almonds (20g).
    #     *   Protein: 8g, Fat: 12g, Carbs: 15g
    #
    # This meal plan prioritizes lean protein sources, whole grains, fruits, and vegetables, while limiting saturated and trans fats to support healthy cholesterol levels.
    # </ideal_output>
    # This example meal plan is well-structured, provides detailed information on food choices and quantities, and aligns with the athlete's goals and restrictions.
    # """

    messages = []
    add_user_message_ollama(messages, prompt)
    chat_response = chat(messages)
    print("prompt inputs chat response:", chat_response)
    return chat_response.get("content", "") if chat_response else ""


# -------- usage AFTER --------
# currtime = str(time.time())
currtime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

dataset_file_with_time = "3-1-2-dataset-" + currtime + ".json"
json_output_file_time = "3-1-2-output-" + currtime + ".json"
html_output_file_time = "3-1-2-output-" + currtime + ".html"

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
    #task_description="Write a compact, concise 1 day meal plan for a single athlete",
    task_description="Створити системний промт на українській мові для чатботу по управління салоном масажу. Чатбот повинен відповідати на запитання клієнтів щодо послуг, цін, запису на масаж та інших питань, пов'язаних з салоном масажу. Промт має бути чітким, інформативним та спрямованим на забезпечення високої якості обслуговування клієнтів а також клієт має змогу записатись на сеанс.",
    # Describe the different inputs that your prompt requires
    prompt_inputs_spec={
        "height": "Person's height in cm",
        "weight": "Person's weight in kg",
        "goal": "Goal of the person",
        "restrictions": "Massage restrictions of the person (e.g. injuries, health conditions, preferences)",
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

    - Maintains calm, warm, spa-appropriate tone throughout
    - Collects all required booking fields before confirming
    - Upsells naturally without pressure
    - Recommends based on customer need, not price
    - Never gives medical advice — redirects appropriately
    - Always ends with one clear next step
    - Escalates complaints to human immediately
    - Handles fully booked slots with waitlist offer
    - Keeps responses under 6 lines for simple queries
    - Asks about health conditions before intense treatments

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
