"""Direct answers using the existing generator model and its cached client."""
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.factory import build_llm

DIRECT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's request directly and concisely. "
    "Be honest about uncertainty. Do not invent sources or citations."
)


class DirectGenerator:
    def __init__(self):
        self.llm = build_llm()

    def generate(self, query: str) -> str:
        return self.llm.invoke([SystemMessage(DIRECT_SYSTEM_PROMPT), HumanMessage(query)]).text
