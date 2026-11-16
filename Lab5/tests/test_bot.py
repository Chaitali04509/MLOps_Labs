"""Offline tests for CustomerServiceBot. A fake client stands in for OpenAI, so no API key or money is needed."""
import logging
from types import SimpleNamespace

import pytest
from src import grade
from src.customer_service_bot import DEFAULT_MODEL, CustomerServiceBot
from tests import test_methods

REPLY = "I'm sorry about that. Here is how we can fix it for you step by step today."


class FakeClient:
    """Mimics client.chat.completions.create and records every call"""

    def __init__(self, reply=REPLY, error=None):
        self.reply = reply
        self.error = error
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def client():
    return FakeClient()


@pytest.fixture
def bot(client):
    return CustomerServiceBot(client=client)


def test_builds_real_client_without_calling_api(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    bot = CustomerServiceBot(api_key="test-key")
    assert bot.client.api_key == "test-key"
    assert bot.model == DEFAULT_MODEL


def test_model_can_be_set_from_env(monkeypatch, client):
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    assert CustomerServiceBot(client=client).model == "my-model"


def test_has_required_tones_and_categories(bot):
    # The course test bench requires these. I added more on top
    assert {"professional", "friendly", "formal", "empathetic"} <= set(bot.valid_tones)
    assert {"refund", "technical_support", "general_inquiry"} <= set(bot.example_database)
    assert len(bot.valid_tones) > 4
    assert len(bot.example_database) > 3


def test_every_example_is_well_formed(bot):
    for category, examples in bot.example_database.items():
        assert examples, f"{category} has no examples"
        for example in examples:
            assert set(example) == {"customer", "response", "tone"}
            assert example["tone"] in bot.valid_tones


def test_example_databases_are_independent(client):
    a = CustomerServiceBot(client=client)
    b = CustomerServiceBot(client=client)
    a.example_database["refund"][0]["tone"] = "changed"
    assert b.example_database["refund"][0]["tone"] != "changed"


def test_load_examples_unknown_category_raises(bot):
    with pytest.raises(ValueError):
        bot.load_examples("returns")


@pytest.mark.parametrize(
    "message, category, tone",
    [
        ("", "refund", "professional"),            # empty message
        ("   ", "refund", "professional"),         # whitespace only
        (None, "refund", "professional"),          # not a string
        ("Help", "invalid_category", "professional"),
        ("Help", "refund", "invalid_tone"),
    ],
)
def test_invalid_input_raises_before_calling_api(bot, client, message, category, tone):
    with pytest.raises(ValueError):
        bot.generate_response(message, category, tone)
    assert client.calls == []


def test_prefers_examples_in_the_requested_tone(bot):
    selected = bot.select_examples("refund", "empathetic")
    assert [ex["tone"] for ex in selected] == ["empathetic"]


def test_falls_back_to_first_two_examples_when_no_tone_matches(bot):
    selected = bot.select_examples("refund", "formal")
    assert selected == bot.example_database["refund"][:2]


def test_empty_example_list_raises(bot):
    with pytest.raises(ValueError):
        bot.select_examples("refund", "formal", examples=[])


def test_few_shot_prompt_has_tone_examples_and_message(bot):
    examples = bot.select_examples("refund", "empathetic")
    prompt = bot._create_prompt("  My blender broke.  ", "refund", "empathetic", examples)
    assert "Tone: empathetic (understanding and compassionate)" in prompt
    assert examples[0]["response"] in prompt
    assert prompt.endswith("Customer: My blender broke.\nAgent:")


def test_zero_shot_prompt_has_no_examples(bot):
    prompt = bot._create_prompt("My blender broke.", "refund", "empathetic", [])
    assert "Example 1" not in prompt
    assert "Customer: My blender broke." in prompt


def test_generate_response_sends_prompt_and_returns_reply(bot, client):
    reply = bot.generate_response("My order is late.", "order_status", "apologetic")
    assert reply == REPLY

    call = client.calls[0]
    assert call["model"] == bot.model
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert "Example 1 (apologetic tone)" in call["messages"][1]["content"]


def test_zero_shot_mode_sends_no_examples(bot, client):
    bot.generate_response("My order is late.", "order_status", "apologetic", use_examples=False)
    assert "Example 1" not in client.calls[0]["messages"][1]["content"]


def test_api_errors_are_logged_and_raised(caplog):
    bot = CustomerServiceBot(client=FakeClient(error=ConnectionError("network down")))
    with caplog.at_level(logging.ERROR), pytest.raises(ConnectionError):
        bot.generate_response("Help me", "refund")
    assert "network down" in caplog.text


@pytest.mark.parametrize("reply", [None, "", "   "])
def test_empty_reply_raises(reply):
    bot = CustomerServiceBot(client=FakeClient(reply=reply))
    with pytest.raises(RuntimeError):
        bot.generate_response("Help me", "refund")


def test_course_test_bench_structure_checks_pass(bot):
    # Response quality needs the real model (see src/grade.py). The other 3 checks don't
    results = test_methods.TestAICustomerServiceBot(bot).run_all_tests()["component_scores"]
    assert results["initialization"]["score"] == 100
    assert results["example_database"]["score"] == 100
    assert results["error_handling"]["score"] == 100


def test_grade_fails_without_api_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert grade.main([]) == 1
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().out


@pytest.mark.parametrize("reply, min_score, expected", [
    # Contains every word the course test bench looks for
    ("Sincere apology. Here are the steps to process your refund and reset your password today.", 90, 0),
    # Too short: response quality scores 60, so the average is 90
    ("Too short.", 90, 0),
    ("Too short.", 95, 1),
])
def test_grade_quality_gate(monkeypatch, tmp_path, reply, min_score, expected):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setattr(grade, "CustomerServiceBot", lambda: CustomerServiceBot(client=FakeClient(reply=reply)))

    assert grade.main(["--min-score", str(min_score)]) == expected
    assert "Overall score" in (tmp_path / "summary.md").read_text()
