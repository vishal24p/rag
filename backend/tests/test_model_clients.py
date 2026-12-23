"""Model roles use their own credentials, endpoints and model IDs."""
from dataclasses import replace

import pytest

from src.llm import factory


def test_chat_roles_are_independent(monkeypatch):
    from src.evaluation.judge import build_judge_llm

    roles = ("gen", "judge", "query_rewrite")
    config = {}
    for role in roles:
        config.update({
            f"{role}_model": f"{role}-model",
            f"{role}_base_url": f"https://{role}.example/v1",
            f"{role}_api_key": f"{role}-test-key",
        })
    monkeypatch.setattr(factory, "settings", replace(
        factory.settings, **config, gen_max_tokens=89, gen_temperature=0.4, judge_temperature=0.1,
        gen_disable_thinking=False,
    ))
    factory.reset_cache()
    try:
        generation = factory.build_llm()
        judge = build_judge_llm()
        rewrite = factory.build_rewrite_llm()
        for role, client in zip(roles, (generation, judge.langchain_llm, rewrite)):
            assert client.model_name == config[f"{role}_model"]
            assert client.openai_api_base == config[f"{role}_base_url"]
            assert client.openai_api_key.get_secret_value() == config[f"{role}_api_key"]
        assert generation is factory.build_llm()
        assert generation.temperature == 0.4
        assert generation.max_tokens == 89
        assert generation.extra_body is None
        assert judge.get_temperature(1) == judge.get_temperature(3) == 0.1
    finally:
        factory.reset_cache()


@pytest.mark.parametrize("field,value", [
    ("provider", "unsupported"), ("base_url", ""), ("api_key", ""), ("model", ""),
])
def test_incomplete_chat_config_names_role(field, value):
    config = dict(provider="openai_compatible", base_url="https://judge.example/v1",
                  api_key="test-key", model="test-model")
    config[field] = value
    with pytest.raises(ValueError, match="JUDGE_" + field.upper()):
        factory._chat_client("JUDGE", **config)


def test_ingestion_and_evaluation_use_same_embedding_endpoint(monkeypatch):
    from src.evaluation import judge

    config = replace(factory.settings, embed_base_url="http://embedded.example:11434",
                     embed_model="existing-index-model")
    monkeypatch.setattr(factory, "settings", config)
    monkeypatch.setattr(judge, "settings", config)
    factory.reset_cache()
    try:
        ingestion = factory.build_embed_model()
        evaluation = judge.build_judge_embeddings().embeddings
        assert ingestion.base_url == evaluation.base_url == config.embed_base_url
        assert ingestion.model_name == evaluation.model == config.embed_model
    finally:
        factory.reset_cache()


def test_disabling_thinking_applies_only_to_generator(monkeypatch):
    config = replace(factory.settings, gen_disable_thinking=True, judge_disable_thinking=False,
                     gen_model="local-model", gen_api_key="local",
                     judge_model="judge-model", judge_api_key="local")
    monkeypatch.setattr(factory, "settings", config)
    factory.reset_cache()
    try:
        assert factory.build_llm().extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
        assert factory.build_judge_chat().extra_body is None
    finally:
        factory.reset_cache()


def test_disabling_judge_thinking_does_not_change_generator(monkeypatch):
    config = replace(factory.settings, gen_disable_thinking=False, judge_disable_thinking=True,
                     gen_model="local-model", gen_api_key="local",
                     judge_model="judge-model", judge_api_key="local")
    monkeypatch.setattr(factory, "settings", config)
    factory.reset_cache()
    try:
        assert factory.build_llm().extra_body is None
        assert factory.build_judge_chat().extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    finally:
        factory.reset_cache()
