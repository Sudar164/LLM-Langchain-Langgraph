
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


# STEP 1: Initialize the Chat Model

llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7,
    max_retries=2,
    timeout=30
)


# STEP 2: Define messages

messages = [
    (
        "system",
        "Explain the difference between LangChain and LangGraph."
    ),
    (
        "human",
        "What are embeddings in Generative AI?"
    )
]


# STEP 3: Invoke the model

response = llm.invoke(messages)


# STEP 4: Display the response

print("AI Response:")
print(response.content)
