"""Tests that need no internet and no API key. Run: python -m pytest"""

import datetime as dt
import json
from types import SimpleNamespace as NS

import pytest

import agent
import tools


def fake_prices(monkeypatch, start, prices):
    first = int(dt.datetime.fromisoformat(start).replace(tzinfo=tools.TZ).timestamp() * 1000)
    series = [[first + i * 3_600_000, p] for i, p in enumerate(prices)]
    monkeypatch.setattr(tools, "_get", lambda path: {"timestamps": [first]} if "index" in path else {"series": series})


def test_key_figures(monkeypatch):
    fake_prices(monkeypatch, "2026-12-29", [50.0] * 22 + [-10.0, 200.0])
    result = tools.get_day_ahead_prices("DE-LU", "2026-12-29")
    assert result["average"] == 53.8
    assert result["lowest"] == {"hour_starting": "22:00", "price": -10.0}
    assert result["highest"] == {"hour_starting": "23:00", "price": 200.0}
    assert result["hours_below_zero"] == 1


def test_missing_day_gives_error(monkeypatch):
    fake_prices(monkeypatch, "2026-12-29", [50.0] * 24 + [None] * 24)
    with pytest.raises(ValueError, match="No prices"):
        tools.get_day_ahead_prices("DE-LU", "2026-12-30")


def test_clock_change_day_has_25_hours(monkeypatch):
    fake_prices(monkeypatch, "2026-10-25", [10.0] * 25)
    assert tools.get_day_ahead_prices("DE-LU", "2026-10-25")["hours_of_data"] == 25


def test_comparison(monkeypatch):
    fake_prices(monkeypatch, "2026-12-27", [40.0] * 24 + [60.0] * 24 + [75.0] * 24)
    result = tools.compare_with_recent_days("DE-LU", "2026-12-29", 2)
    assert (result["average_earlier_days"], result["difference"], result["difference_percent"]) == (50.0, 25.0, 50)


def test_bad_zone_is_refused():
    with pytest.raises(ValueError):
        tools.get_day_ahead_prices("XX", "2026-12-29")


def test_number_check():
    evidence = '{"date": "2026-12-29", "average": 53.8, "hour_starting": "22:00", "zone": "DK1"}'
    assert agent.unsupported_numbers("DK1 averaged 53.8 at 22:00 on 2026-12-29.", evidence) == []
    assert agent.unsupported_numbers("Average 54.9 at 21:00.", evidence) == ["21:00", "54.9"]


class FakeClient:
    """Plays back prepared model replies instead of calling Groq."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.chat = NS(completions=NS(create=lambda **k: NS(choices=[NS(message=self.replies.pop(0))])))


def tool_call(name, **arguments):
    return NS(content=None, tool_calls=[NS(id="1", function=NS(name=name, arguments=json.dumps(arguments)))])


def text(content):
    return NS(content=content, tool_calls=None)


def test_agent_uses_tool_and_fixes_invented_number(monkeypatch):
    fake_prices(monkeypatch, "2026-12-29", [50.0] * 24)
    client = FakeClient(tool_call("get_day_ahead_prices", zone="DK1", date="2026-12-29"),
                        text("The average was 99.9 EUR/MWh."), text("The average was 50.0 EUR/MWh."))
    summary, log, checked = agent.run_agent(client, "model", "DK1", "2026-12-29")
    assert checked and "50.0" in summary
    assert log[1]["unsupported_numbers"] == ["99.9"]


def test_agent_stops_after_max_steps(monkeypatch):
    fake_prices(monkeypatch, "2026-12-29", [50.0] * 24)
    call = tool_call("get_day_ahead_prices", zone="DK1", date="2026-12-29")
    _, _, checked = agent.run_agent(FakeClient(*[call] * agent.MAX_STEPS), "model", "DK1", "2026-12-29")
    assert not checked


def test_tool_error_goes_back_to_model():
    assert "error" in agent.run_tool("no_such_tool", "{}")
    assert "error" in agent.run_tool("get_day_ahead_prices", "not json")


def test_service_follows_the_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "abc")
    assert agent.choose_service()[0] == "Groq"
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    assert agent.choose_service()[0] == "Gemini"


def test_gemini_signature_is_kept():
    call = tool_call("get_day_ahead_prices").tool_calls[0]
    assert "extra_content" not in agent.copy_call(call)
    call.extra_content = {"google": {"thought_signature": "abc"}}
    assert agent.copy_call(call)["extra_content"]["google"]["thought_signature"] == "abc"

def test_cheapest_hours(monkeypatch):
    fake_prices(monkeypatch, "2026-12-29", [50.0] * 2 + [10.0] * 4 + [50.0] * 18)
    result = tools.get_cheapest_hours("DE-LU", "2026-12-29")
    assert result["first_hour"] == "02:00"
    assert result["last_hour"] == "05:00"
    assert result["average_price"] == 10
