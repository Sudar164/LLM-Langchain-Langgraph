import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Initialize the LLM
llm = ChatGroq(
    model = os.getenv("MODEL"),
    api_key = os.getenv("GROQ_API_KEY"),
    temperature = 0.7,
    max_retries = 2,
    timeout = 30
)

# 2. Create the prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an helpful AI Assistant."
    ),
    (
        "human",
        "{question}"
    )
])

# 3. Create the Chain
chain = prompt | llm | StrOutputParser()

# 4. Execute with Error Handling

try:
    response = chain.invoke(
        {"question": "Explain API in simple terms"}
    )
    print("AI Response:")
    print(response)

except Exception as error:
    print("\nSomething went wrong!!")
    print("Error Details:", error)