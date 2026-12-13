import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# 1. Define the expected output structure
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


# 2. Create the output parser
parser = PydanticOutputParser(
    pydantic_object=Expense
)

# 3. Initialize the LLM
llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# 4. Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expense extraction assistant.

        Extract expense information from the user's message.

        Return the result according to these instructions:
        {format_instructions}
        """
    ),
    ("human", "{expense_text}")
])

# 5. Add parser instructions to the prompt
prompt = prompt.partial(
    format_instructions=parser.get_format_instructions()
)

# 6. Build the LCEL chain
chain = prompt | llm | parser

# 7. Invoke the chain
result = chain.invoke({
    "expense_text": "I paid 120 rupees for my bus ticket."
})

# 8. Display the result
print("Extracted Expense:")
print(result)

print("\nAmount:", result.amount)
print("Currency:", result.currency)
print("Category:", result.category)
print("Description:", result.description)

print("\nResult Type:")
print(type(result))
