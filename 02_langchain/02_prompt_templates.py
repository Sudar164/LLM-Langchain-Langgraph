
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# STEP 1: Initialize the model

llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7
)


# STEP 2: Create a reusable chat prompt template

prompt_template = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are an experienced {role}."
        "Explain concepts in a {style} manner."
    ),
    (
        "human",
        "Explain {topic}."
    )
])


# STEP 3: Provide dynamic values

prompt_value = prompt_template.invoke({

    "role": "Data Engineer",

    "style": "simple and practical",

    "topic": "ETL pipelines"

})


# STEP 4: Send formatted prompt to the LLM

response = llm.invoke(prompt_value)


# STEP 5: Display the response

print("AI Response:")
print(response.content)
