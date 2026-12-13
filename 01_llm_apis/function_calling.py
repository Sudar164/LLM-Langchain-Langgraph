
import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# ==================================================
# STEP 1: CREATE PYTHON FUNCTIONS
# ==================================================

def add_numbers(a, b):
    return a + b


def multiply_numbers(a, b):
    return a * b


def subtract_numbers(a, b):
    return a - b


def divide_numbers(a, b):

    if b == 0:
        raise ZeroDivisionError("Division by zero is not allowed.")

    return a / b


# ==================================================
# STEP 2: DEFINE TOOL SCHEMAS
# ==================================================

tools = [

    {
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Add two numbers together",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "multiply_numbers",
            "description": "Multiply two numbers together",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "subtract_numbers",
            "description": "Subtract the second number from the first",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "divide_numbers",
            "description": "Divide the first number by the second number",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    }

]


# ==================================================
# STEP 3: REGISTER AVAILABLE FUNCTIONS
# ==================================================

available_functions = {

    "add_numbers": add_numbers,
    "multiply_numbers": multiply_numbers,
    "subtract_numbers": subtract_numbers,
    "divide_numbers": divide_numbers

}


# ==================================================
# STEP 4: SEND USER QUERY TO LLM
# ==================================================

user_prompt = "Divide 100 by 0"

messages = [

    {
        "role": "system",
        "content": (
            "You are a helpful mathematical assistant. "
            "For every arithmetic calculation, you MUST use "
            "the appropriate calculator tool. "
            "Never calculate arithmetic operations yourself. "
            "Explain calculation errors clearly."
        )
    },

    {
        "role": "user",
        "content": user_prompt
    }

]


response = client.chat.completions.create(

    model=os.getenv("MODEL"),

    messages=messages,

    tools=tools,

    tool_choice="auto",

    temperature=0

)


# ==================================================
# STEP 5: EXTRACT THE LLM RESPONSE
# ==================================================

response_message = response.choices[0].message


# ==================================================
# STEP 6: CHECK AND EXECUTE TOOL CALLS
# ==================================================

if response_message.tool_calls:

    # Add the assistant's tool-call message to history

    messages.append(
        response_message.model_dump(exclude_none=True)
    )

    for tool_call in response_message.tool_calls:

        function_name = tool_call.function.name

        function_args = json.loads(
            tool_call.function.arguments
        )

        print("\nFunction requested:", function_name)

        print("Arguments:", function_args)

        try:

            if function_name not in available_functions:

                raise ValueError("Unknown function requested.")

            function_to_call = available_functions[function_name]

            result = function_to_call(**function_args)

        except ZeroDivisionError as e:

            result = f"Error: {str(e)}"

        except Exception as e:

            result = f"Tool execution failed: {str(e)}"


        print("Tool result:", result)


        # Send the tool execution result back to the LLM

        messages.append({

            "role": "tool",

            "tool_call_id": tool_call.id,

            "name": function_name,

            "content": str(result)

        })


    # ==================================================
    # STEP 7: GET FINAL RESPONSE FROM LLM
    # ==================================================

    final_response = client.chat.completions.create(

        model=os.getenv("MODEL"),

        messages=messages,

        temperature=0

    )

    print(
        "\nAssistant:",
        final_response.choices[0].message.content
    )


else:

    # LLM responded directly without calling a tool

    print(
        "\nAssistant:",
        response_message.content
    )
