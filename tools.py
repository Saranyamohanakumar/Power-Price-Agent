"""Tools the agent can use. Python does all the maths here, not the AI model."""

import datetime as dt
from zoneinfo import ZoneInfo

import requests

# SMARD is the German regulator's electricity data site. No key needed, licence CC BY 4.0.
# These are the files behind the charts on smard.de, not a documented API, so they could change.
SMARD = "https://www.smard.de/app/chart_data"
TZ = ZoneInfo("Europe/Berlin")  # every zone below uses this time

# SMARD gives each data series a number.
PRICE_SERIES = {"DE-LU": 4169, "AT": 4170, "BE": 4996, "DK1": 252, "DK2": 253, "FR": 254, "NL": 256}
FORECAST_SERIES = {"wind_onshore": 123, "wind_offshore": 3791, "solar": 125}
ZONES = list(PRICE_SERIES)


def _get(path):
    response = requests.get(f"{SMARD}/{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def _load(series, start, end):
    """Hourly values from start to end. Returns {date: [("HH:00", value), ...]}."""
    first = dt.datetime.combine(start, dt.time(), TZ).timestamp() * 1000
    last = dt.datetime.combine(end + dt.timedelta(days=1), dt.time(), TZ).timestamp() * 1000
    weeks = sorted(_get(f"{series}/DE/index_hour.json")["timestamps"])
    days = {}
    # SMARD keeps one file per week, named after the week's first millisecond.
    for week, next_week in zip(weeks, weeks[1:] + [float("inf")]):
        if week < last and next_week > first:
            for time, value in _get(f"{series}/DE/{series}_DE_hour_{week}.json")["series"]:
                if first <= time < last and value is not None:
                    local = dt.datetime.fromtimestamp(time / 1000, TZ)
                    days.setdefault(local.date(), []).append((f"{local.hour:02d}:00", value))
    return days


def _check(zone, date):
    if zone not in ZONES:
        raise ValueError(f"Unknown zone {zone}. Choose one of {ZONES}")
    return dt.date.fromisoformat(date)


def _mean(values):
    return sum(values) / len(values)


def get_day_ahead_prices(zone, date):
    """Key figures for one day of day-ahead prices."""
    day = _check(zone, date)
    days = _load(PRICE_SERIES[zone], day, day)
    if day not in days:
        raise ValueError(f"No prices for {zone} on {date}. Tomorrow's prices normally appear in the early afternoon.")
    hours = days[day]
    low = min(hours, key=lambda h: h[1])
    high = max(hours, key=lambda h: h[1])
    return {
        "zone": zone,
        "date": date,
        "unit": "EUR/MWh",
        "hours_of_data": len(hours),
        "average": round(_mean([p for _, p in hours]), 1),
        "lowest": {"hour_starting": low[0], "price": round(low[1], 1)},
        "highest": {"hour_starting": high[0], "price": round(high[1], 1)},
        "hours_below_zero": sum(p < 0 for _, p in hours),
    }


def compare_with_recent_days(zone, date, days=7):
    """Compare the day's average price with the days just before it."""
    day = _check(zone, date)
    days = int(days)
    if not 1 <= days <= 30:
        raise ValueError("days must be between 1 and 30")
    data = _load(PRICE_SERIES[zone], day - dt.timedelta(days=days), day)
    if day not in data:
        raise ValueError(f"No prices for {zone} on {date}")
    today = _mean([p for _, p in data[day]])
    earlier = [_mean([p for _, p in hours]) for d, hours in data.items() if d < day]
    if not earlier:
        raise ValueError("No earlier days to compare with")
    usual = _mean(earlier)
    return {
        "zone": zone,
        "date": date,
        "unit": "EUR/MWh",
        "average_this_day": round(today, 1),
        "days_compared": len(earlier),
        "average_earlier_days": round(usual, 1),
        "difference": round(today - usual, 1),
        # A percentage means nothing if the usual price is near or below zero.
        "difference_percent": round(100 * (today - usual) / usual) if usual > 5 else None,
    }


def get_german_wind_solar_forecast(date):
    """Average forecast wind and solar power in Germany for one day, in GW."""
    day = dt.date.fromisoformat(date)
    result = {"country": "Germany", "date": date, "unit": "GW, average over the day"}
    for kind, series in FORECAST_SERIES.items():
        hours = _load(series, day, day).get(day)
        # MWh in one hour is the same as average MW. Divide by 1000 for GW.
        result[kind] = round(_mean([v for _, v in hours]) / 1000, 1) if hours else "no data"
    return result

def get_cheapest_hours(zone, date, hours=4):
    """Find the cheapest hours in a row for one day."""
    day = _check(zone, date)
    hours = int(hours)
    if not 1 <= hours <= 23:
        raise ValueError("hours must be between 1 and 23")
    days = _load(PRICE_SERIES[zone], day, day)
    if day not in days:
        raise ValueError(f"No prices for {zone} on {date}")
    times = [time for time, price in days[day]]
    prices = [price for time, price in days[day]]

    best_start = None      # nothing remembered yet
    best_average = None

    for start in range(len(prices) - hours + 1):
        group = prices[start:start + hours]
        average = sum(group) / hours
        if best_average is None or average < best_average:
           best_start = start          # remember this group
           best_average = average

    if best_start is None:
        raise ValueError("Not enough prices for that many hours")
    return {
        "zone": zone,
        "date": date,
        "unit": "EUR/MWh",
        "hours": hours,
        "first_hour": times[best_start],
        "last_hour": times[best_start + hours - 1],
        "average_price": round(best_average, 1),
    }

# The model never sees the code above. It only sees these descriptions.
_ZONE = {"type": "string", "enum": ZONES, "description": "Price zone, for example DE-LU for Germany"}
_DATE = {"type": "string", "description": "Date as YYYY-MM-DD"}


def _describe(function, description, properties, required):
    return {"type": "function", "function": {
        "name": function.__name__, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOLS = {f.__name__: f for f in [
    get_day_ahead_prices, compare_with_recent_days, get_german_wind_solar_forecast, get_cheapest_hours]}

TOOL_DESCRIPTIONS = [
    _describe(get_day_ahead_prices,
              "Average, lowest and highest hourly day-ahead power price for one zone and day.",
              {"zone": _ZONE, "date": _DATE}, ["zone", "date"]),
    _describe(compare_with_recent_days,
              "Compare a day's average price with the average of the days before it.",
              {"zone": _ZONE, "date": _DATE, "days": {"type": "integer", "description": "1 to 30, normally 7"}},
              ["zone", "date"]),
        _describe(get_german_wind_solar_forecast,
              "Forecast wind and solar power in Germany. Useful when the German price is unusual.",
              {"date": _DATE}, ["date"]),
    _describe(get_cheapest_hours,
              "Find the cheapest hours in a row for one zone and day.",
              {"zone": _ZONE, "date": _DATE, "hours": {"type": "integer", "description": "1 to 23, normally 4"}},
              ["zone", "date"]),
]
 