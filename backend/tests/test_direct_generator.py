from types import SimpleNamespace

from langchain_core.messages import AIMessage

from src.generation.direct import DIRECT_SYSTEM_PROMPT, DirectGenerator


def test_direct_reuses_client_and_own_prompt(monkeypatch):
    calls = []
    client = SimpleNamespace(invoke=lambda messages: calls.append(messages) or AIMessage(content="answer"))
    monkeypatch.setattr("src.generation.direct.build_llm", lambda: client)
    generator = DirectGenerator()
    assert generator.llm is client
    assert generator.generate("hello") == "answer"
    assert calls[0][0].content == DIRECT_SYSTEM_PROMPT
    assert calls[0][1].content == "hello"
    assert "passages" not in DIRECT_SYSTEM_PROMPT.lower()
