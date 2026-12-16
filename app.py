#!/usr/bin/env python3
"""
Weather Travel Agent (console application)

Flow at each scheduled time:
  1. Fetch current, hourly and daily forecast from Open-Meteo (no key needed).
  2. Ask Groq which models exist and use one only if it is marked active.
  3. Build travel guidance (rules always, AI tips when a model is active).
  4. Print clean tables and email them through Gmail SMTP.

Install:  pip install requests openai
Run:      python app.py

Optional environment variables (otherwise you are asked at start):
  GROQ_API_KEY         key from console.groq.com
  SMTP_EMAIL           Gmail address that sends the report
  SMTP_APP_PASSWORD    16-character Google App Password (not your normal password)
"""

import html
import json
import os
import re
import smtplib
import ssl
import sys
import textwrap
import time
import unicodedata
from datetime import datetime, timedelta
from email.message import EmailMessage
from getpass import getpass

try:
    import requests
    from openai import OpenAI
except ImportError:
    sys.exit("Missing packages. Run: pip install requests openai")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465

# Tried in this order. A model is used only if Groq reports it as active.
PREFERRED_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Freezing drizzle", 57: "Heavy freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Heavy freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Showers", 82: "Violent showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}

TRAVEL_MODES = {"1": "Car", "2": "Bike", "3": "Walking", "4": "Public transport"}


# ---------------------------------------------------------------- helpers

def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def clean(text):
    """Remove emoji, pictographs and extra whitespace."""
    kept = "".join(
        ch for ch in str(text)
        if unicodedata.category(ch) not in ("So", "Cs", "Co", "Cn")
        and ch not in "️︎‍⃣"
    )
    return " ".join(kept.split())


def num(value, unit=""):
    return "n/a" if value is None else f"{value:g}{unit}"


# ---------------------------------------------------------------- input

def ask(prompt, check, error):
    while True:
        value = input(prompt).strip()
        try:
            result = check(value)
            if result is not None:
                return result
        except ValueError:
            pass
        print(error)


def in_range(low, high):
    def check(value):
        value = value.strip().rstrip("°º").strip()
        number = float(value)
        return number if low <= number <= high else None
    return check


def valid_email(value):
    return value if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value) else None


def valid_emails(value):
    addresses = [address.strip() for address in re.split(r"[,;]", value)]
    if addresses and all(valid_email(address) for address in addresses):
        return list(dict.fromkeys(addresses))
    return None


def valid_time(value):
    return datetime.strptime(value, "%H:%M").strftime("%H:%M")


def collect_settings():
    print("\n=== Weather Agent ===\n")
    cfg = {
        "lat": ask("Latitude  (-90 to 90)   : ", in_range(-90, 90),
                   "Enter a number from -90 to 90."),
        "lon": ask("Longitude (-180 to 180) : ", in_range(-180, 180),
                   "Enter a number from -180 to 180."),
        "place": clean(input("Location name (optional): ")) or "Selected location",
    }

    print("\nTravel mode: 1) Car  2) Bike  3) Walking  4) Public transport")
    cfg["mode"] = ask("Choose 1-4: ", TRAVEL_MODES.get, "Choose 1, 2, 3 or 4.")

    env_sender = os.getenv("SMTP_EMAIL", "").strip()
    cfg["sender"] = env_sender if valid_email(env_sender) else ask(
        "\nSender Gmail address    : ", valid_email, "Enter a valid email.")
    cfg["password"] = (os.getenv("SMTP_APP_PASSWORD")
                       or getpass("Gmail App Password      : ")).replace(" ", "")
    cfg["receivers"] = ask(
        "Receiver email address(es), comma-separated: ", valid_emails,
        "Enter valid email addresses separated by commas.")
    cfg["groq_key"] = (os.getenv("GROQ_API_KEY")
                       or getpass("Groq API key (Enter to skip AI): ")).strip()

    print("\nSchedule: 1) Run once now  2) Once at a set time  "
          "3) Daily at a set time  4) Every N minutes  5) Every hour")
    cfg["schedule"] = ask("Choose 1-5: ",
                          lambda v: v if v in ("1", "2", "3", "4", "5") else None,
                          "Choose 1, 2, 3, 4 or 5.")
    if cfg["schedule"] in ("2", "3"):
        cfg["at"] = ask("Time in 24-hour HH:MM (this computer's clock): ",
                        valid_time, "Example: 07:30")
    elif cfg["schedule"] == "4":
        cfg["every"] = ask("Interval in minutes (15 or more): ",
                           lambda v: int(v) if int(v) >= 15 else None,
                           "Enter a whole number, 15 or more.")
    return cfg


# ---------------------------------------------------------------- weather

def fetch_weather(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "forecast_days": 7,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "precipitation,weather_code,wind_speed_10m,wind_gusts_10m",
        "hourly": "temperature_2m,precipitation_probability,precipitation,"
                  "weather_code,wind_speed_10m,visibility",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_sum,precipitation_probability_max,"
                 "wind_speed_10m_max,uv_index_max",
    }
    for attempt in range(1, 4):
        try:
            response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt == 3:
                raise
            log(f"Weather fetch failed ({exc}). Retrying.")
            time.sleep(5 * attempt)


def upcoming_hours(data, count=24):
    """Hourly rows starting from the current hour at the location."""
    hourly = data["hourly"]
    now_hour = data["current"]["time"][:13]
    rows = [
        {key: values[i] for key, values in hourly.items()}
        for i, stamp in enumerate(hourly["time"])
        if stamp[:13] >= now_hour
    ]
    return rows[:count]


# ---------------------------------------------------------------- guidance

def rule_guidance(data, mode):
    """Deterministic travel advice for the next 24 hours."""
    hours = upcoming_hours(data)

    def values(key):
        return [h[key] for h in hours if h.get(key) is not None]

    rain_chance = max(values("precipitation_probability"), default=0)
    rain_total = sum(values("precipitation"))
    wind = max(values("wind_speed_10m"), default=0)
    temps = values("temperature_2m")
    visibility = min(values("visibility"), default=None)
    codes = set(values("weather_code"))
    uv = data["daily"]["uv_index_max"][0]

    tips = []
    if rain_chance >= 50 or rain_total >= 1:
        tips.append(("Umbrella",
                     f"Carry an umbrella or raincoat. Rain chance up to "
                     f"{rain_chance:g}%, about {rain_total:.1f} mm expected."))
    else:
        tips.append(("Umbrella", "Not essential. Little rain expected."))

    wet = rain_chance >= 50 or rain_total >= 1
    if mode == "Car":
        advice = ("Check wipers, headlights, brakes and tyre grip. Keep extra "
                  "stopping distance." if wet else
                  "Do the usual check of fuel, tyre pressure and coolant.")
        tips.append(("Car preparation", advice))
    elif mode == "Bike":
        if wet or wind >= 35:
            advice = ("Wear a rain jacket and helmet, check brakes and tyres, "
                      "ride slowly. Consider another transport if it gets heavy.")
        else:
            advice = "Good for riding. Wear a helmet and check brakes and chain."
        tips.append(("Bike preparation", advice))
    elif mode == "Walking":
        tips.append(("Footwear", "Wear non-slip waterproof shoes." if wet
                     else "Comfortable shoes are fine."))
    else:
        tips.append(("Public transport", "Leave early to allow for delays." if wet
                     else "No weather delays expected."))

    if codes & {95, 96, 99}:
        tips.append(("Storm warning",
                     "Thunderstorm forecast. Avoid open areas and delay travel "
                     "if possible."))
    if codes & {56, 57, 66, 67, 71, 73, 75, 77, 85, 86}:
        tips.append(("Snow or ice",
                     "Slippery roads possible. Avoid two-wheelers."))
    if wind >= 40:
        tips.append(("Strong wind", f"Wind up to {wind:g} km/h. Take care on "
                                    "bridges and open roads."))
    if codes & {45, 48} or (visibility is not None and visibility < 1000):
        tips.append(("Low visibility", "Use low-beam or fog lights and slow down."))
    if temps and max(temps) >= 35:
        tips.append(("Heat", "Carry water and avoid long exposure at midday."))
    if temps and min(temps) <= 10:
        tips.append(("Cold", "Wear a warm layer or jacket."))
    if uv is not None and uv >= 6:
        tips.append(("Sun", f"High UV today ({uv:g}). Use sunscreen and sunglasses."))
    return tips


# ---------------------------------------------------------------- Groq AI

def select_active_model(client):
    """Return a model Groq currently marks as active, or None."""
    active = [
        m.id for m in client.models.list().data
        if getattr(m, "active", False) is True
    ]
    for name in PREFERRED_MODELS:
        if name in active:
            return name
    return None


def ai_guidance(api_key, data, cfg):
    """Return (tips, model_name). Never stops the report if the AI fails."""
    if not api_key:
        return [], "Not used (no API key)"
    try:
        client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=60)
        model = select_active_model(client)
        if model is None:
            log("No preferred model is active. AI step skipped.")
            return [], "Not used (no active model)"

        log(f"Using active model: {model}")
        summary = {
            "location": cfg["place"],
            "travel_mode": cfg["mode"],
            "current": data["current"],
            "next_24_hours": upcoming_hours(data)[::3],
            "daily": data["daily"],
        }
        reply = client.chat.completions.create(
            model=model,
            temperature=0.2,
            max_completion_tokens=2000,
            messages=[
                {"role": "system", "content":
                    "You are a travel weather assistant. Use only the data given. "
                    "Reply with JSON only, in this form: "
                    '{"tips":[{"topic":"...","advice":"..."}]}. '
                    "Give 3 to 5 short practical tips, including the outlook for "
                    "the coming days. No emoji, no markdown. Units are Celsius, "
                    "mm and km/h."},
                {"role": "user", "content": json.dumps(summary)},
            ],
        )
        text = reply.choices[0].message.content or ""
        parsed = json.loads(text[text.index("{"):text.rindex("}") + 1])
        tips = [(clean(t["topic"]), clean(t["advice"])) for t in parsed["tips"]]
        return tips[:5], model
    except Exception as exc:  # the report must still go out
        log(f"AI step failed: {exc}")
        return [], "Not used (AI request failed)"


# ---------------------------------------------------------------- report

def build_sections(data, cfg):
    """Return a list of (title, headers, rows) used by console and email."""
    cur = data["current"]
    daily = data["daily"]
    ai_tips, model = ai_guidance(cfg["groq_key"], data, cfg)

    sections = [
        ("Current Weather", ["Item", "Value"], [
            ["Location", cfg["place"]],
            ["Coordinates", f"{cfg['lat']}, {cfg['lon']}"],
            ["Local time", cur["time"].replace("T", " ")],
            ["Condition", WEATHER_CODES.get(cur["weather_code"], "Unknown")],
            ["Temperature", num(cur["temperature_2m"], " C")],
            ["Feels like", num(cur["apparent_temperature"], " C")],
            ["Humidity", num(cur["relative_humidity_2m"], " %")],
            ["Precipitation", num(cur["precipitation"], " mm")],
            ["Wind / gusts", f"{num(cur['wind_speed_10m'])} / "
                             f"{num(cur['wind_gusts_10m'])} km/h"],
        ]),
        ("Next 24 Hours",
         ["Time", "Condition", "Temp", "Rain chance", "Wind"],
         [[h["time"][11:16],
           WEATHER_CODES.get(h["weather_code"], "Unknown"),
           num(h["temperature_2m"], " C"),
           num(h["precipitation_probability"], " %"),
           num(h["wind_speed_10m"], " km/h")]
          for h in upcoming_hours(data)[::3]]),
        ("7-Day Forecast",
         ["Date", "Condition", "Min", "Max", "Rain chance", "Rain"],
         [[daily["time"][i],
           WEATHER_CODES.get(daily["weather_code"][i], "Unknown"),
           num(daily["temperature_2m_min"][i], " C"),
           num(daily["temperature_2m_max"][i], " C"),
           num(daily["precipitation_probability_max"][i], " %"),
           num(daily["precipitation_sum"][i], " mm")]
          for i in range(len(daily["time"]))]),
        (f"Travel Guidance ({cfg['mode']}, next 24 hours)",
         ["Topic", "Advice"],
         [list(t) for t in rule_guidance(data, cfg["mode"])]),
    ]
    if ai_tips:
        sections.append(("AI Travel Tips", ["Topic", "Advice"],
                         [list(t) for t in ai_tips]))
    return sections, model


def text_table(headers, rows, max_width=56):
    rows = [[str(c) for c in row] for row in rows]
    widths = [min(max_width, max(len(r[i]) for r in [headers] + rows))
              for i in range(len(headers))]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def render(row):
        cells = [textwrap.wrap(c, w) or [""] for c, w in zip(row, widths)]
        out = []
        for n in range(max(len(c) for c in cells)):
            out.append("|" + "|".join(
                f" {(c[n] if n < len(c) else ''):<{w}} "
                for c, w in zip(cells, widths)) + "|")
        return out

    result = [line] + render(headers) + [line]
    for row in rows:
        result += render(row)
    return "\n".join(result + [line])


def text_report(sections, model):
    parts = [f"\n{title}\n{text_table(headers, rows)}"
             for title, headers, rows in sections]
    parts.append(f"\nAI model: {model}\nWeather data: Open-Meteo.com")
    return "\n".join(parts)


def html_report(sections, model, place):
    cell = "border:1px solid #c8ced6;padding:8px 10px;text-align:left;"
    body = [f"<h2 style='margin:0 0 12px'>Weather and Travel Report: "
            f"{html.escape(place)}</h2>"]
    for title, headers, rows in sections:
        body.append(f"<h3 style='margin:20px 0 8px'>{html.escape(title)}</h3>")
        body.append("<table style='border-collapse:collapse;width:100%;"
                    "font-size:14px'><tr>")
        body += [f"<th style='{cell}background:#1f4e79;color:#fff'>"
                 f"{html.escape(h)}</th>" for h in headers]
        body.append("</tr>")
        for n, row in enumerate(rows):
            shade = "#f3f6f9" if n % 2 else "#ffffff"
            body.append(f"<tr style='background:{shade}'>" + "".join(
                f"<td style='{cell}'>{html.escape(str(c))}</td>" for c in row
            ) + "</tr>")
        body.append("</table>")
    body.append(f"<p style='font-size:12px;color:#666'>AI model: "
                f"{html.escape(model)}<br>Weather data: Open-Meteo.com</p>")
    return ("<html><body style='font-family:Arial,sans-serif;color:#222;"
            "max-width:760px'>" + "".join(body) + "</body></html>")


# ---------------------------------------------------------------- email

def send_email(cfg, subject, text_body, html_body):
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = cfg["sender"]
    message["To"] = ", ".join(cfg["receivers"])
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=60,
                          context=ssl.create_default_context()) as server:
        server.login(cfg["sender"], cfg["password"])
        server.send_message(message, to_addrs=cfg["receivers"])


# ---------------------------------------------------------------- agent

def run_agent(cfg):
    """One complete cycle. Errors are reported without stopping the schedule."""
    try:
        log("Fetching weather from Open-Meteo.")
        data = fetch_weather(cfg["lat"], cfg["lon"])
        sections, model = build_sections(data, cfg)
        report = text_report(sections, model)
        print(report)

        subject = f"Weather Report: {cfg['place']} - {datetime.now():%d %b %Y %H:%M}"
        send_email(cfg, subject, report,
                   html_report(sections, model, cfg["place"]))
        log(f"Email sent to {', '.join(cfg['receivers'])}.")
    except smtplib.SMTPAuthenticationError:
        log("Email login failed. Use a Google App Password, not your normal one.")
    except Exception as exc:
        log(f"Run failed: {exc}")


def next_daily(at, now):
    hour, minute = map(int, at.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target if target > now else target + timedelta(days=1)


def wait_until(target):
    log(f"Next run at {target:%Y-%m-%d %H:%M}. Press Ctrl+C to stop.")
    while (remaining := (target - datetime.now()).total_seconds()) > 0:
        time.sleep(min(remaining, 30))  # short sleeps survive PC sleep/resume


def run_schedule(cfg):
    choice = cfg["schedule"]
    if choice == "1":
        run_agent(cfg)
    elif choice == "2":
        wait_until(next_daily(cfg["at"], datetime.now()))
        run_agent(cfg)
    elif choice == "3":
        while True:
            wait_until(next_daily(cfg["at"], datetime.now()))
            run_agent(cfg)
    elif choice in ("4", "5"):
        interval = cfg["every"] if choice == "4" else 60
        while True:
            run_agent(cfg)
            wait_until(datetime.now() + timedelta(minutes=interval))


def main():
    try:
        run_schedule(collect_settings())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")


if __name__ == "__main__":
    main()