import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# STEP 1: Initialize the model

llm = ChatGroq(
    model = os.getenv("MODEL"),
    api_key = os.getenv("GROQ_API_KEY"),
    temperature = 0.7
)

# STEP 2: Create a reusable chat prompt template

prompt_template = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are an experienced {role}."
        "Explain concepts in {style} manner."
    ),

    (
        "human",
        "Explain {topic}."
    )

])

# Create output parser

parser = StrOutputParser()

# STEP 3: Create the LCEL chain

chain = prompt_template | llm | parser

# STEP 4: Execute the chain

response = chain.invoke({
    "role": "GenAI Engineer",
    "style": "crip and clear",
    "topic": "LangGraph"
})

# STEP 5: Display the response

print("AI Response:")
print(response)

print("\nResponse Type:")
print(type(response))