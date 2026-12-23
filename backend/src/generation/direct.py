"""Direct answers using the existing generator model and its cached client."""
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.factory import build_llm
from src.prompt_config import prompt_text

DIRECT_SYSTEM_PROMPT = prompt_text("direct", "system")


class DirectGenerator:
    def __init__(self):
        self.llm = build_llm()

    def generate(self, query: str) -> str:
        return self.llm.invoke([SystemMessage(DIRECT_SYSTEM_PROMPT), HumanMessage(query)]).text
