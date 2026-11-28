from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
load_dotenv()
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langchain.agents import create_agent
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet

    Args: 
    The query to search for

    Returns:
    The search result

    """
    return tavily.search(query = query)

llm = ChatAnthropic(model = "claude-haiku-4-5",max_tokens = 500)
tools = [search]
agent = create_agent(model=llm,tools=tools)


def main():
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in tokyo")})
    print(result)

if __name__ == "__main__":
    main()
