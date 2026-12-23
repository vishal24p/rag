import pytest

from src import prompt_config


def test_reads_packaged_chat_and_gateway_prompts(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert "{context}" in prompt_config.prompt_text("rag", "user")
    assert "{query}" in prompt_config.prompt_text("rag", "user")
    assert prompt_config.prompt_text("direct", "system")
    assert prompt_config.prompt_text("rewrite", "system")
    assert "{kb_description}" in prompt_config.prompt_text("jev", "retrieval_route", "instructions")
    assert prompt_config.prompt_text("jev", "request_block", "criteria", "true")
    assert prompt_config.prompt_text("jev", "request_block", "criteria", "false")


@pytest.mark.parametrize("data", [{}, {"direct": None}, {"direct": {"system": False}},
                                  {"direct": {"system": "  "}}])
def test_rejects_missing_or_invalid_prompt(monkeypatch, data):
    monkeypatch.setattr(prompt_config, "_PROMPTS", data)
    with pytest.raises(ValueError, match="direct.system"):
        prompt_config.prompt_text("direct", "system")
