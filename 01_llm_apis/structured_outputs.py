
import os
import json
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# STEP 1: Define Pydantic model

class Expense(BaseModel):

    amount: float = Field(gt=0)

    currency: Literal["INR"]

    category: Literal[
        "Food",
        "Transport",
        "Entertainment",
        "Shopping",
        "Utilities",
        "Other"
    ]

    description: str


# STEP 2: Define JSON Schema

expense_schema = {
    "type": "object",
    "properties": {
        "amount": {
            "type": "number"
        },
        "currency": {
            "type": "string",
            "enum": ["INR"]
        },
        "category": {
            "type": "string",
            "enum": [
                "Food",
                "Transport",
                "Entertainment",
                "Shopping",
                "Utilities",
                "Other"
            ]
        },
        "description": {
            "type": "string"
        }
    },
    "required": [
        "amount",
        "currency",
        "category",
        "description"
    ],
    "additionalProperties": False
}


# STEP 3: Define prompts

SYSTEM_PROMPT = """
You are an expense information extraction assistant.

Extract expense details from the user's message.

Rules:
1. Represent Indian rupees as INR.
2. Select the closest matching expense category.
3. Bus, train, taxi and petrol belong to Transport.
4. Lunch, dinner and groceries belong to Food.
5. Movies belong to Entertainment.
6. Keep the description short and meaningful.
"""


user_prompt = "I spent 150 rupees on bus travel."


# STEP 4: Call Groq API with Structured Outputs

response = client.chat.completions.create(

    model=os.getenv("MODEL"),

    messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ],

    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "expense_extraction",
            "strict": True,
            "schema": expense_schema
        }
    },

    temperature=0

)


# STEP 5: Extract response

result = response.choices[0].message.content

print("Raw LLM Response:")
print(result)


# STEP 6: Validate using Pydantic

expense = Expense.model_validate_json(result)

print("\nValidated Expense:")
print(expense)


# STEP 7: Display individual fields

print("\nExpense Details:")

print("Amount:", expense.amount)
print("Currency:", expense.currency)
print("Category:", expense.category)
print("Description:", expense.description)
