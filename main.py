import os
from re import A
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from typing import List
from callbacks import AgentCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import Tool, tool

load_dotenv()


@tool
def get_text_length(text: str) -> int:
    """
    Returns the length of the given text by characters.
    """

    print(f"get_text_length enter with {text=}")
    text = text.strip("'\n").strip('"')

    return len(text)


def find_tool_by_name(tools: List[Tool], name: str) -> Tool:
    for tool in tools:
        if tool.name == name:
            return tool
    raise ValueError(f"Tool with name {name} not found")


class FinalAnswer(BaseModel):
    final_answer: str


def main():
    print("Hello from ReAct-langchain!")
    tools = [get_text_length]

    google_api_key = os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        api_key=google_api_key,
        callbacks=[AgentCallbackHandler()],
        verbose=True,
    )

    llm_with_tools = llm.bind_tools(tools)

    #Start conversation
    messages = [HumanMessage(content="How many characters are in the word: 'Boquita'?")]

    while True:
        ai_message = llm_with_tools.invoke(messages)
        print("AI Message:", ai_message)

        # If the model decides to call tools, execute them and return results
        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if len(tool_calls) > 0:
            messages.append(ai_message)
            for tool_call in tool_calls:
                # tool_call is typically a dict with keys: id, type, name, args
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("args", {})
                tool_call_id = tool_call.get("id")
                tool_to_use = find_tool_by_name(tools, tool_name)
                observation = tool_to_use.invoke(tool_args)
                print(f"Tool Observation for {tool_name}: {observation}")
                messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))
            # Continue loop to allow the model to use the observations
            continue

        # No tool calls -> final answer
        print(ai_message.content)
        break


if __name__ == "__main__":
    main()
