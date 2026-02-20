from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import os
import json
import re

# ==============================
# CONFIG
# ==============================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Set GROQ_API_KEY in environment variables")

client = Groq(api_key=GROQ_API_KEY)
MODEL_NAME = "openai/gpt-oss-20b"

app = FastAPI()

# ==============================
# IN-MEMORY DATA (Prototype)
# ==============================

inventory = {
    "aloo": {"required": 1000, "current": 400, "bonus": 5000, "max_price": 22},
    "tomato": {"required": 800, "current": 300, "bonus": 3000, "max_price": 25},
    "gajar": {"required": 600, "current": 200, "bonus": 2000, "max_price": 18},
}

conversation_memory = {}

# ==============================
# SIMPLE MARKET PRICE (STATIC)
# ==============================

market_prices = {
    "aloo": 18,
    "tomato": 20,
    "gajar": 15,
}

# ==============================
# HELPER FUNCTIONS
# ==============================

def extract_crop_and_quantity(text):
    text = text.lower()

    qty_match = re.search(r"(\d+)", text)
    quantity = int(qty_match.group(1)) if qty_match else None

    crop = None
    for c in inventory.keys():
        if c in text:
            crop = c
            break

    return crop, quantity


def calculate_offer(crop, quantity):
    data = inventory[crop]

    market_price = market_prices[crop]
    price = min(market_price + 2, data["max_price"])

    total = price * quantity

    if quantity >= 100:
        total += data["bonus"]

    # Update stock
    inventory[crop]["current"] += quantity

    return {
        "market_price": market_price,
        "price_per_kg": price,
        "total_amount": total
    }


def call_llm(messages):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.3
    )
    return response.choices[0].message.content


# ==============================
# AGENT LOGIC
# ==============================

SYSTEM_PROMPT = """
You are an AI procurement executive for a farmer supply chain company.

Rules:
- If farmer mentions crop but not quantity → ask for quantity.
- If farmer mentions quantity but crop was mentioned earlier → combine.
- If both crop and quantity available → generate final offer message.
- Be polite in Hindi.
"""


def run_agent(name, phone, location, message):

    if phone not in conversation_memory:
        conversation_memory[phone] = []

    conversation_memory[phone].append({
        "role": "user",
        "content": message
    })

    # Step 1: Ask LLM to extract structured info
    extraction_prompt = f"""
You are an agricultural procurement assistant.

From the conversation below, extract:
- crop (aloo, tomato, gajar)
- quantity (integer in kg)

If not available, return null.

Return ONLY JSON:

{{
  "crop": "...",
  "quantity": ...
}}

Conversation:
{conversation_memory[phone]}
"""

    extraction_response = call_llm([
        {"role": "system", "content": "Extract structured data only."},
        {"role": "user", "content": extraction_prompt}
    ])

    try:
        parsed = json.loads(extraction_response)
        crop = parsed.get("crop")
        quantity = parsed.get("quantity")
    except:
        crop = None
        quantity = None

    # Step 2: If crop + quantity available → calculate offer
    if crop in inventory and quantity:

        result = calculate_offer(crop, quantity)

        offer_prompt = f"""
Farmer name: {name}
Location: {location}

Crop: {crop}
Quantity: {quantity} kg
Market price: ₹{result['market_price']}
Offer price: ₹{result['price_per_kg']}
Total amount: ₹{result['total_amount']}

Generate a confident and polite Hindi message explaining the offer.
"""

        final_message = call_llm([
            {"role": "system", "content": "You generate final business responses in Hindi."},
            {"role": "user", "content": offer_prompt}
        ])

        conversation_memory[phone].append({
            "role": "assistant",
            "content": final_message
        })

        return final_message

    # Step 3: Otherwise continue conversation naturally
    normal_reply = call_llm([
    {
        "role": "system",
        "content": """
    You are a procurement calling agent for farmers.

    Rules:
    - Ask only ONE short question at a time.
    - Do NOT give long explanations.
    - Do NOT ask multiple questions.
    - Be concise.
    - Continue from previous conversation context.
    - Focus only on crop and quantity.
    """
        }
    ] + conversation_memory[phone])

    conversation_memory[phone].append({
        "role": "assistant",
        "content": normal_reply
    })

    return normal_reply


# ==============================
# API
# ==============================

class ChatRequest(BaseModel):
    name: str
    phone: str
    location: str
    message: str


@app.get("/")
def home():
    return {"message": "Krishi AI Prototype Running 🌾"}


@app.post("/chat")
def chat(data: ChatRequest):
    reply = run_agent(
        data.name,
        data.phone,
        data.location,
        data.message
    )
    return {"response": reply}