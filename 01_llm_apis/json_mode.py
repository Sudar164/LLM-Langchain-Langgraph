
import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# STEP 1: Define the system prompt

SYSTEM_PROMPT = """
You are an expense information extraction assistant.

Extract expense information from the user's message.

Return the following fields:
- amount
- currency
- category
- description

Return only a valid JSON object.
"""


# STEP 2: Define the user input

user_prompt = "I spent 500 rupees watching a movie."


# STEP 3: Send the request to Groq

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
        "type": "json_object"
    },

    temperature=0

)


# STEP 4: Extract the LLM response

result = response.choices[0].message.content

print("Raw LLM Response:")
print(result)


# STEP 5: Convert JSON string into Python dictionary

expense_data = json.loads(result)

print("\nPython Dictionary:")
print(expense_data)


# STEP 6: Access individual fields

print("\nExtracted Expense Details:")

print("Amount:", expense_data["amount"])
print("Currency:", expense_data["currency"])
print("Category:", expense_data["category"])
print("Description:", expense_data["description"])
