import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Initialize the llm
llm = ChatGroq(
    model = os.getenv("MODEL"),
    api_key = os.getenv("GROQ_API_KEY"),
    temperature = 0.7
)

# 2. Create the prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI Tutor"
    ),
    (
        "human",
        "{question}"
    )
])

# 3. Create the chain
chain = prompt | llm | StrOutputParser()

# 4. Stream the process
print("AI Response:\n")

for chunk in chain.stream(
    {
        "question":"Explain how an AI agent uses tools."
    }
):
    print(chunk, end = "", flush = True)

print("\n\nStreaming Completed.")