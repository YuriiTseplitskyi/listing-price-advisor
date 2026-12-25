import io
import json
import urllib.error

import pytest

from price_advisor.llm import (
    Comparable,
    FeatureImpact,
    LLMError,
    OpenAIChatClient,
    OpenAIClientConfig,
    PricingLLMInput,
    PricingReasoner,
    build_messages,
    llm_enabled,
)

ANSWER = {
    "final_price": 950,
    "confidence": "high",
    "summary_uk": "Коротко",
    "detailed_explanation_uk": "Докладно",
    "feature_reasons": [
        {
            "attribute_label": "Стан",
            "attribute_value": "новий",
            "impact": "increase",
            "explanation_uk": "Новий товар дорожчий",
        }
    ],
}
REQUEST = PricingLLMInput(
    target_title="Лампа",
    model_price=900,
    comparables=[Comparable("Лампа синя", "", 880), Comparable("Лампа", "", 920)],
    feature_impacts=[FeatureImpact("box_included", 0.2, "1", "Коробка")],
)


@pytest.fixture
def reasoner():
    return PricingReasoner(OpenAIChatClient(OpenAIClientConfig(api_key="test-value")))


def answer_with(monkeypatch, content):
    body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(body)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return sent


@pytest.mark.parametrize(
    ("switch", "key", "enabled"), [("", "k", False), ("1", "", False), ("1", "k", True)]
)
def test_needs_both_the_switch_and_a_key(monkeypatch, switch, key, enabled):
    monkeypatch.setenv("PRICE_ADVISOR_LLM", switch)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert llm_enabled() is enabled


def test_answer_is_parsed(monkeypatch, reasoner):
    sent = answer_with(monkeypatch, json.dumps(ANSWER))
    result = reasoner.analyze(REQUEST)
    assert result.final_price == 950
    assert result.feature_reasons[0].attribute_label == "Стан"
    assert sent[0]["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"final_price": 1}', None, json.dumps(ANSWER | {"final_price": 0})],
)
def test_bad_answers_become_one_error_type(monkeypatch, reasoner, content):
    answer_with(monkeypatch, content)
    with pytest.raises(LLMError):
        reasoner.analyze(REQUEST)


def test_http_error_does_not_leak_the_key(monkeypatch, reasoner):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "no", {}, io.BytesIO(b"test-value"))

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(LLMError, match="HTTP 401") as caught:
        reasoner.analyze(REQUEST)
    assert "test-value" not in str(caught.value)
    assert "test-value" not in repr(reasoner.client.config)


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("network call"))
    client = OpenAIChatClient(OpenAIClientConfig(api_key=""))
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        client.chat_json_schema(messages=[], json_schema={})


def test_prompt_holds_the_market_and_the_model_price():
    text = json.dumps(build_messages(REQUEST), ensure_ascii=False)
    for expected in ("Лампа синя", "880", "900", "Коробка"):
        assert expected in text
