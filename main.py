from typing import List
from pydantic import BaseModel,Field
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
load_dotenv()
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient
from langchain_tavily import TavilySearch

tavily = TavilyClient()

class Source(BaseModel):
    """Schema of the source used by the agent"""

    url:str = Field(description = "The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the Agent response with answer and source"""
    answer:str = Field(description = "The agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="The list of sources used to generate the answer")

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over the internet

#     Args: 
#     The query to search for

#     Returns:
#     The search result

#     """
#     return tavily.search(query = query)


llm = ChatAnthropic(model = "claude-haiku-4-5",max_tokens = 500)
tools = [TavilySearch()]
agent = create_agent(model=llm,tools=tools,response_format=AgentResponse)


def main():
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in tokyo")})
    print(result)

if __name__ == "__main__":
    main()
