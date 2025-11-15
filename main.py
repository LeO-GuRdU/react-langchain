import os
from re import A
from tabnanny import verbose
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.tools.render import render_text_description
from langchain_core.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from langchain_core.agents import AgentAction, AgentFinish
from typing import Union, List
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_classic.agents.format_scratchpad import format_log_to_str
from callbacks import AgentCallbackHandler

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

    template = """
	Answer the following questions as best you can. You have access to the following tools:

	{tools}

	Use the following format:

	Question: the input question you must answer
	Thought: you should always think about what to do
	Action: the action to take, should be one of [{tool_names}]
	Action Input: the input to the action
		(then you will receive the tool result externally)
	Thought: I now know the final answer
	Final Answer: the final answer to the original input question

	Begin!

	Question: {input}
	Thought: {agent_scratchpad}
	"""

    prompt = PromptTemplate.from_template(template).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([tool.name for tool in tools]),
    )

    google_api_key = os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        api_key=google_api_key,
        callbacks=[AgentCallbackHandler()],
        stop=["Observation:"],
        verbose=True,
    )

    intermediate_steps: List[Union[AgentAction, AgentFinish]] = []

    agent = (
        {
            "input": lambda x: x["input"],
            "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
        }
        | prompt
        | llm
        | ReActSingleInputOutputParser()
    )

    agent_step = ""
    while not isinstance(agent_step, AgentFinish):
        agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
            {
                "input": "What is the length of the word Boca",
                "agent_scratchpad": intermediate_steps,
            }
        )
        print("Response:", agent_step)

        if isinstance(agent_step, AgentAction):
            name = agent_step.tool
            tool_to_use = find_tool_by_name(tools, name)
            tool_input = agent_step.tool_input

            observation = tool_to_use.func(str(tool_input))
            print("Observation:", observation)
            intermediate_steps.append((agent_step, str(observation)))

    if isinstance(agent_step, AgentFinish):
        print(agent_step, AgentFinish)

    print("Final Response:", agent_step)


if __name__ == "__main__":
    main()
