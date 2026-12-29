# Power price agent

A small AI agent that collects day-ahead electricity prices from SMARD (the German regulator's data site) and writes a short daily summary.

It is an agent, not a fixed script: the AI model decides which tools to call and when it has enough information. Python does all the maths.

## Run it

```
pip install -r requirements.txt
copy .env.example .env        (Windows; use cp on Mac or Linux)
python agent.py
python agent.py --zone NL --date 2026-12-29
python -m pytest
```

Put one free API key in `.env` first. Either service works:

- Gemini: https://aistudio.google.com/apikey
- Groq: https://console.groq.com/keys

If both keys are there, the agent uses Gemini.

Zones: DE-LU, AT, BE, DK1, DK2, FR, NL. Each run saves a summary and a log of every step in `reports/`.

## How it works

1. `agent.py` sends the task and the tool descriptions to the model (Gemini 3.5 Flash-Lite, or gpt-oss-120b on Groq).
2. The model asks for a tool. Python runs it and sends the result back. This repeats, for at most 8 steps.
3. The model writes the summary.
4. Python checks that every number in the summary came from a tool. If not, the model gets one chance to correct it. If it fails again, the report carries a warning.

## Limits

- The number check ignores minus signs, and can't tell if a real number is used in the wrong place.
- It reads the files behind the SMARD charts. They are public but not a documented API, so they could change.
- It describes prices. It does not forecast them or give trading advice.

## How it was built

The first version was written by an AI assistant. I then extended and tested it with AI guidance:

- Added a tool, `get_cheapest_hours`, that finds the cheapest hours in a row, and a test for it.
- Ran the agent on five different days in Germany, the Netherlands and Western Denmark, including a day with negative prices and a day with no data.
- Found that it checked the wind forecast on a normal day, when it was not needed. I made the rule clearer, and it then worked on both days I tested again.
- Improved the instructions so that the summary describes price drops and hours clearly.

Data: Bundesnetzagentur | SMARD.de, CC BY 4.0
