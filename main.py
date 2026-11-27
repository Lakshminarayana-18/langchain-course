from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
load_dotenv()

def main():
    information = """
    Jen-Hsun "Jensen" Huang born February 17, 1963 is a Taiwanese and American electrical engineer and business executive who is the co-founder, president, and chief executive officer (CEO) of Nvidia, one of the world's most valuable companies. As of November 2026, Forbes estimates his net worth at US$143.4 billion, making him the 13th-wealthiest person in the world.

    Born in Taipei, Huang spent his childhood in Taiwan and Thailand before immigrating to the United States. After earning a master's degree from Stanford University, he launched Nvidia alongside Chris Malachowsky and Curtis Priem from a Denny's restaurant in San Jose, California, in 1993. Huang led the company out of near-bankruptcy during the 1990s and oversaw its expansion from graphics processing unit (GPU) development into high-performance computing and artificial intelligence (AI).

    Under Huang's leadership, Nvidia experienced massive growth during the AI boom, becoming the first company to reach a market capitalization of more than $5 trillion in 2025. He briefly resigned from Nvidia in 2026 after reports of extramarital affairs, including one with a woman suspected of Chinese espionage, but was later reinstated. U.S. intelligence officials later said that there was no evidence that the affair was directed by the Chinese government.
    """


    summary_template = """
    Give 2 interesting facts about the person mentioned in the text {information} """

    summary_prompt_template = PromptTemplate(input_variables=["information"],template = summary_template)

    llm = ChatAnthropic(model ="claude-haiku-4-5",temperature = 0.8, max_tokens = 1024)
    #llm = ChatOllama(model ="gemma3:270m",temperature = 0.5)
    chain = summary_prompt_template | llm
    response = chain.invoke(input = {"information" : information})
    print(response.content)

if __name__ == "__main__":
    main()
