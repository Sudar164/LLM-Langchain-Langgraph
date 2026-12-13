
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

load_dotenv()


# Define calculator tools

@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def subtract_numbers(a: float, b: float) -> float:
    """Subtract the second number from the first number."""
    return a - b


@tool
def multiply_numbers(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def divide_numbers(a: float, b: float) -> str:
    """Divide the first number by the second number."""

    if b == 0:
        return "Error: Cannot divide by zero."

    return str(a / b)


tools = [
    add_numbers,
    subtract_numbers,
    multiply_numbers,
    divide_numbers
]

# 2. Initialize the LLM

llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_retries=2,
    timeout=30
)

llm_with_tools = llm.bind_tools(tools)

# 3. Create the tool lookup

tools_by_name = {
    tool.name: tool
    for tool in tools
}

# 4. Resusable Agent Function

def run_agent(user_query: str):

    messages = [
        SystemMessage(
            content="""
            You are a helpful calculator assistant.

            Use the provided calculator tools whenever
            mathematical calculations are required.

            For general questions, answer directly.
            """
        ),
        HumanMessage(content=user_query)
    ]

    max_iterations = 5

    for iteration in range(max_iterations):

        # Ask the LLM for the next action
        response = llm_with_tools.invoke(messages)

        # Add the assistant response to conversation
        messages.append(response)

        # Check whether the LLM requested tools
        if not response.tool_calls:
            return response.content

        # Execute all requested tools
        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name not in tools_by_name:
                tool_result = f"Unknown tool: {tool_name}"

            else:
                try:
                    selected_tool = tools_by_name[tool_name]
                    tool_result = selected_tool.invoke(tool_args)

                except Exception as error:
                    tool_result = f"Tool execution failed: {error}"

            print(f"\nTool executed: {tool_name}")
            print(f"Tool result: {tool_result}")

            # Send the tool result back to the LLM
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call_id
                )
            )

    return "Maximum tool-calling iterations reached."

# 5. Run the Agent

if __name__ == "__main__":

    while True:

        user_query = input("\nYou: ")

        if user_query.lower() in ["exit", "quit"]:
            print("Agent stopped.")
            break

        try:
            result = run_agent(user_query)

            print("\nAI:", result)

        except Exception as error:
            print("\nApplication error:", error)
