
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Initialize the LLM
llm = ChatGroq(
    model=os.getenv("MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7
)

# 2. Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI tutor. "
        "Answer questions clearly and remember the conversation context."
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# 3. Create the LCEL chain
chain = prompt | llm | StrOutputParser()

# 4. Create an in-memory store for conversations
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# 5. Add conversation history to the chain
conversation_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

# 6. Define a session ID
session_id = "user_1"

# 7. Start the conversation
while True:
    user_input = input("\nYou: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Ending conversation...")
        break

    try:
        response = conversation_chain.invoke(
            {"question": user_input},
            config={
                "configurable": {
                    "session_id": session_id
                }
            }
        )

        print("\nAI:", response)

    except Exception as e:
        print("\nError:", e)
