"""Power price agent: collects day-ahead prices and writes a short summary.

Run:  python agent.py                             (Germany, today)
      python agent.py --zone NL --date 2026-12-29
"""

import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, BadRequestError, OpenAI

from tools import TOOL_DESCRIPTIONS, TOOLS, TZ, ZONES

# Two free services. The agent uses the first one that has a key in the .env file.
SERVICES = {
    "GEMINI_API_KEY": ("Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash-lite"),
    "GROQ_API_KEY": ("Groq", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
}
MAX_STEPS = 8  # stops the agent from looping forever

INSTRUCTIONS = """You are a power market assistant. Write a short summary of day-ahead power prices.

How to work:
- Get the prices for the day, then compare them with recent days.
- Wait for the comparison result before you decide about the wind and solar forecast.
- Check the forecast only if the zone is DE-LU and difference_percent is 20 or more, or -20 or less.
  For example, 9 means do not check it, and -54 means check it.
- Find the cheapest 4 hours in a row. Give the first and last hour exactly as the tool returns them.
- If a tool gives an error, fix your request or say plainly what is missing.

How to write:
- At most 120 words, in plain English, with EUR/MWh for prices.
- Use only numbers that a tool returned. Copy them exactly. Do not calculate new ones.
- Write dates as YYYY-MM-DD and hours as HH:00.
- Wind and solar may help explain a price, but do not say they caused it.
- Write "54 percent lower", never "-54 percent lower".
- For the cheapest hours, say that the last hour starts at that time, for example "the last one starting at 05:00".
- Do not give trading advice."""


def choose_service():
    """Return the service name, address, model and key."""
    for key_name, service in SERVICES.items():
        key = os.getenv(key_name, "").strip()
        if key and "paste_your" not in key:
            return *service, key
    raise SystemExit("No key found. Put GEMINI_API_KEY or GROQ_API_KEY in a file called .env (see README.md).")


def copy_call(call):
    """Copy a tool call into the message history."""
    copy = {"id": call.id, "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments}}
    # Gemini adds a signature to its tool calls and refuses the next request without it.
    extra = getattr(call, "extra_content", None)
    if extra:
        copy["extra_content"] = extra
    return copy


def run_tool(name, arguments):
    """Run one tool. Errors go back to the model as text so it can react."""
    try:
        return TOOLS[name](**json.loads(arguments or "{}"))
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
TIME_OR_DATE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}")


def unsupported_numbers(summary, evidence):
    """Return numbers, times and dates in the summary that are not in the evidence.

    It ignores minus signs, and it can't tell if a real number is used in the wrong place.
    """
    summary = re.sub(r"(?<=\d),(?=\d{3})", "", summary)
    known_times = set(TIME_OR_DATE.findall(evidence))
    known_numbers = {float(n) for n in NUMBER.findall(TIME_OR_DATE.sub(" ", evidence))}
    bad = [t for t in TIME_OR_DATE.findall(summary) if t not in known_times]
    bad += [n for n in NUMBER.findall(TIME_OR_DATE.sub(" ", summary)) if float(n) not in known_numbers]
    return bad


def ask_model(client, model, messages):
    """The model sometimes writes a broken tool call and the service answers 400, so try once more."""
    for attempt in (1, 2):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, tools=TOOL_DESCRIPTIONS,
            ).choices[0].message
        except BadRequestError:
            if attempt == 2:
                raise


def run_agent(client, model, zone, date):
    """The agent loop: the model picks a tool, Python runs it, repeat until it writes the summary."""
    task = f"Summarise the power prices for zone {zone} on {date}."
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": task}]
    evidence = task
    log = []
    corrected = False

    for _ in range(MAX_STEPS):
        reply = ask_model(client, model, messages)

        if reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": [
                copy_call(c) for c in reply.tool_calls]})
            for call in reply.tool_calls:
                print(f"  tool: {call.function.name} {call.function.arguments}")
                result = run_tool(call.function.name, call.function.arguments)
                text = json.dumps(result)
                if "error" not in result:
                    evidence += "\n" + text
                log.append({"tool": call.function.name, "arguments": call.function.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            continue

        summary = (reply.content or "").strip()
        bad = unsupported_numbers(summary, evidence)
        log.append({"summary": summary, "unsupported_numbers": bad})
        if summary and not bad:
            return summary, log, True
        if corrected:
            return summary, log, False
        print(f"  check failed, asking for a correction: {bad or 'empty answer'}")
        corrected = True
        messages += [{"role": "assistant", "content": summary}, {"role": "user", "content":
                     f"These numbers did not come from a tool: {bad}. Rewrite the summary using only tool numbers."}]

    return "The agent stopped because it used too many steps.", log, False


def main():
    parser = argparse.ArgumentParser(description="Summarise day-ahead power prices")
    parser.add_argument("--zone", default="DE-LU", choices=ZONES)
    parser.add_argument("--date", default=dt.datetime.now(TZ).date().isoformat(), help="YYYY-MM-DD")
    args = parser.parse_args()
    try:
        dt.date.fromisoformat(args.date)
    except ValueError:
        parser.error("--date must look like 2026-12-29")

    load_dotenv()
    service, address, model, key = choose_service()
    client = OpenAI(api_key=key, base_url=address, max_retries=5)

    print(f"Working on {args.zone}, {args.date}, using {service}")
    try:
        summary, log, checked = run_agent(client, model, args.zone, args.date)
    except APIError as error:
        details = getattr(getattr(error, "response", None), "text", "")
        raise SystemExit(f"{service} gave an error: {error}\n{details}")
    if not checked:
        summary = "WARNING: this summary did not pass the number check.\n\n" + summary
    print("\n" + summary)

    folder = Path("reports")
    folder.mkdir(exist_ok=True)
    name = f"{args.date}_{args.zone}"
    source = "Data: Bundesnetzagentur | SMARD.de, CC BY 4.0"
    (folder / f"{name}.md").write_text(f"# {args.zone} {args.date}\n\n{summary}\n\n{source}\n", encoding="utf-8")
    (folder / f"{name}_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nSaved in {folder / name}.md")


if __name__ == "__main__":
    main()
