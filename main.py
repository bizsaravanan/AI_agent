from dotenv import load_dotenv
import os
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()


# 1. Define the tool
@tool
def get_date():
    """Returns the current date and time."""
    return datetime.now().strftime("%Y-%m-%d")


# 2. Setup LLM and bind the tool
llm = ChatOllama(model="qwen2.5:3b")
tools = [get_date]
# This tells the LLM that these tools exist
llm_with_tools = llm.bind_tools(tools)

# 3. Simple Logic Loop (Manual Agent)
user_query = input("Enter your query (e.g., 'What date is it?'): ")
messages = [HumanMessage(content=user_query)]

# First call: AI decides if it needs a tool
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

# Check if the AI wants to call a tool
if ai_msg.tool_calls:
    for tool_call in ai_msg.tool_calls:
        # Execute the function
        selected_tool = {"get_date": get_date}[tool_call["name"]]
        tool_output = selected_tool.invoke(tool_call["args"])

        # Feed the tool result back to the AI
        messages.append(ToolMessage(tool_output, tool_call_id=tool_call["id"]))

    # Second call: AI generates final answer based on tool output
    final_response = llm_with_tools.invoke(messages)
    print("\nAI Response:", final_response.content)
else:
    print("\nAI Response:", ai_msg.content)