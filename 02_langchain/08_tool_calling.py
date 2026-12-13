
from langchain_core.tools import tool


@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


@tool
def multiply_numbers(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


@tool
def divide_numbers(a: float, b: float) -> str:
    """Divide the first number by the second number."""

    if b == 0:
        return "Error: Cannot divide by zero."

    return str(a / b)


tools = [
    add_numbers,
    multiply_numbers,
    divide_numbers
]


import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# Make tools available to the LLM
# llm_with_tools = llm.bind_tools(tools)
llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)


from langchain_core.messages import HumanMessage

messages = [
    (
        "system",
        """
        You are a calculator assistant.

        You MUST use the provided calculator tools
        for all mathematical calculations.

        Never calculate the answer yourself.
        Always call the appropriate tool.
        """
    ),
    (
        "human",
        "Calculate 250 * 4 using the calculator."
    )
]

response = llm_with_tools.invoke(messages)

# print("LLM Response:")
# print(response)

# print("\nTool Calls:")
# print(response.tool_calls)

# print("LLM Response:")
# print(response)

# print("\nTool Calls:")
# print(response.tool_calls)


from langchain_core.messages import ToolMessage

# 1. Create a dictionary of available tools
tools_by_name = {
    tool.name: tool
    for tool in tools
}

messages.append(response)

# 2. Process tool calls
for tool_call in response.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    # 3. Find the requested tool
    selected_tool = tools_by_name[tool_name]

    # 4. Execute the Python function
    tool_result = selected_tool.invoke(tool_args)

    print("\nExecuting Tool:", tool_name)
    print("Tool Result:", tool_result)

    # 5. Append the assistant tool-call message
    

    # 6. Append the tool execution result
    messages.append(
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tool_call["id"]
        )
    )


# 5. Final response
final_response = llm.invoke(messages)

print("\nFinal AI Response:")
print(final_response.content)