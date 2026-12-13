import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Send request to LLM
response = client.chat.completions.create(
    model = os.getenv("MODEL"),
    messages = [
        {
            "role": "system",
            "content": "You are a friendly SQL tutor."
        },
        {
            "role": "user",
            "content": "Explain INNER JOIN in SQL with an example."
        }
    ],
    temperature = 0.3,
    max_completion_tokens = 500,
    stream = True
)

# # Extract and print response
# answer = response.choices[0].message.content
for chunk in response:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end='', flush=True)
print()
# print(answer)