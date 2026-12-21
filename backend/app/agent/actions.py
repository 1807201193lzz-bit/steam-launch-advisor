"""Deterministic helpers used by the agent's nodes.

- research_queries: turns the model's negative SHAP factors into documentation searches, so what the
  agent looks up is driven by the data mining results, not by guesswork
- launch_milestones: a launch timeline built from the planned release date and Steamworks rules
- calendar_ics / report_pdf: the files produced by the agent's actions
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from fpdf import FPDF

from app.ml.predictor import OUTLOOK_LABELS, SUCCESS_DEFINITION

DOCS = "https://partner.steamgames.com/doc/"

# (feature prefix or name) -> (documentation search, category in the corpus)
FACTOR_QUERIES: list[tuple[tuple[str, ...], str, str | None]] = [
    (("lang_", "n_languages", "n_audio_languages"),
     "How should I localize my game and store page into more languages?", "localization"),
    (("log_price", "is_free"), "How do I set my game's price and regional pricing?", "pricing"),
    (("release_month", "release_weekday", "is_q4_release", "is_weekend_release"),
     "How do I choose and set the release date of my game?", "release"),
    (("achievements", "cat_steam_achievements"), "How do Steam achievements work and how many can a game have?",
     "features"),
    (("cat_steam_cloud",), "How do I add Steam Cloud saves to my game?", "features"),
    (("cat_",  "n_categories"), "Which Steamworks features should my game support?", "features"),
    (("n_screenshots", "log_about_length"),
     "What are the rules for store page screenshots, capsule art and the game description?", "store_page"),
    (("self_published", "pub_prior_games", "dev_prior_games"),
     "How can a new developer build visibility and wishlists on Steam?", "marketing"),
    (("genre_", "segment", "n_genres"), "How do tags and genres affect where my game appears on Steam?",
     "store_page"),
    (("uses_ai",), "What are the rules for disclosing AI-generated content on Steam?", "policies"),
    (("mature_content", "required_age"), "How does the content survey and age rating work?", "policies"),
]
BRANCH_QUERIES = {
    "low": ("How can a demo and Steam Next Fest help build wishlists before launch?", "events"),
    "moderate": ("How can a demo and Steam Next Fest help build wishlists before launch?", "events"),
    "high": ("How should I plan a launch discount and visibility at release?", "pricing"),
}


def research_queries(negative_factors: list[dict], risk_level: str, max_queries: int = 4) -> list[dict]:
    """One search per negative factor (most harmful first) plus one for the risk branch; no duplicates."""
    queries: list[dict] = []
    for factor in negative_factors:
        for prefixes, question, category in FACTOR_QUERIES:
            if factor["feature"].startswith(prefixes):
                if all(q["question"] != question for q in queries):
                    queries.append({"question": question, "category": category, "because": factor["label"]})
                break
        if len(queries) >= max_queries - 1:
            break
    question, category = BRANCH_QUERIES[risk_level]
    if all(q["question"] != question for q in queries):
        queries.append({"question": question, "category": category,
                        "because": f"outlook: {OUTLOOK_LABELS[risk_level]}"})
    return queries


# ---------------------------------------------------------------- timeline
NEXT_FEST_MONTH_DAY = [(2, 23), (6, 8), (10, 12)]   # approximate start dates of the three yearly editions


def _next_fest_before(release: date, today: date) -> date | None:
    """Latest Next Fest edition that starts at least two weeks before release and is still in the future."""
    options = [date(y, m, d) for y in (release.year - 1, release.year) for m, d in NEXT_FEST_MONTH_DAY]
    options = [d for d in options if today < d <= release - timedelta(days=14)]
    return max(options) if options else None


# Lead times. Rules and recommendations come from the Steamworks docs in docs_corpus/steamworks:
STORE_REVIEW_DAYS = 10     # "submit your store page at least 7 business days before you want it live" (~10 days)
COMING_SOON_MIN_DAYS = 14  # rule: "you must have a Coming Soon page up for at least two weeks before releasing"
BUILD_REVIEW_LEAD = 30     # our planning lead time for the build review (the docs give no fixed number)


def earliest_release(today: date, store_page_live: bool = False) -> date:
    """First release date that leaves time for the store page review and two weeks of Coming Soon."""
    return today + timedelta(days=(0 if store_page_live else STORE_REVIEW_DAYS) + COMING_SOON_MIN_DAYS)


def launch_milestones(release: date, today: date | None = None, store_page_live: bool = False) -> list[dict[str, Any]]:
    """Dated launch tasks. No task is placed in the past: when a lead time cannot be met any more, the task is
    moved to the earliest possible day and gets a `warning`; `kind` tells a Steam rule from a recommendation
    and from an estimated event date."""
    today = today or date.today()
    milestones: list[dict[str, Any]] = []
    if not store_page_live:
        page_live = max(release - timedelta(days=180), today + timedelta(days=STORE_REVIEW_DAYS))
        latest_allowed = release - timedelta(days=COMING_SOON_MIN_DAYS)
        warning = None
        if page_live > latest_allowed:
            warning = (f"Conflict: the Coming Soon page must be live by {latest_allowed.isoformat()} (two weeks before "
                       f"release), but with the store page review it can go live on {page_live.isoformat()} at the "
                       f"earliest. Move the release to {earliest_release(today).isoformat()} or later.")
        milestones += [
            {"date": page_live - timedelta(days=STORE_REVIEW_DAYS), "title": "Submit store page for review",
             "kind": "recommendation",
             "detail": "Valve recommends submitting the store page at least 7 business days before it should go live.",
             "source": DOCS + "store/review_process"},
            {"date": page_live, "title": "Coming Soon page goes live (start collecting wishlists)", "kind": "rule",
             "detail": "Rule: the Coming Soon page must be live at least two weeks before release; "
                       "earlier gives more time to collect wishlists.",
             "source": DOCS + "store/coming_soon", **({"warning": warning} if warning else {})},
        ]
    fest = _next_fest_before(release, today)
    if fest:
        milestones.append({"date": fest, "title": "Steam Next Fest (approximate date)", "kind": "estimate",
                           "detail": "Register a publicly playable demo; check Steamworks for the exact dates "
                                     "and registration deadline.", "source": DOCS + "marketing/upcoming_events/nextfest"})
    build = release - timedelta(days=BUILD_REVIEW_LEAD)
    build_warning = None
    if build < today:
        build = today
        build_warning = (f"Less than {BUILD_REVIEW_LEAD} days are left before release: submit the release build for "
                         "review as soon as possible, since the review may ask for changes.")
    milestones += [
        {"date": build, "title": "Submit release build for review", "kind": "recommendation",
         "detail": f"The build must pass review before the game can be released; plan about {BUILD_REVIEW_LEAD} days.",
         "source": DOCS + "store/review_process", **({"warning": build_warning} if build_warning else {})},
        {"date": release, "title": "Release day (optional launch discount)", "kind": "target",
         "detail": "Optional launch discount: must be set up before release, runs 7-14 days; Valve suggests about 10-15%.",
         "source": DOCS + "marketing/discounts"},
        {"date": release + timedelta(days=30), "title": "30-day review of sales and reviews", "kind": "recommendation",
         "detail": "Compare wishlist conversion and review score; plan the first seasonal sale.",
         "source": DOCS + "marketing/discounts"},
    ]
    return sorted(({**m, "date": m["date"].isoformat()} for m in milestones), key=lambda m: m["date"])


def timeline_warnings(milestones: list[dict[str, Any]]) -> list[str]:
    return [m["warning"] for m in milestones if m.get("warning")]


# ---------------------------------------------------------------- files
def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def calendar_ics(plan_id: str, game_name: str, milestones: list[dict]) -> str:
    """iCalendar file (RFC 5545) with one all-day event per milestone; opens in Outlook/Google Calendar."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Steam Launch Advisor//EN", "CALSCALE:GREGORIAN"]
    for i, m in enumerate(milestones):
        day = date.fromisoformat(m["date"])
        lines += ["BEGIN:VEVENT", f"UID:{plan_id}-{i}@steam-launch-advisor", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{day:%Y%m%d}", f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
                  f"SUMMARY:{_ics_escape(f'{game_name}: {m['title']}')}",
                  f"DESCRIPTION:{_ics_escape(' '.join(filter(None, [m.get('warning'), m['detail'],
                                                                     'Source: ' + m.get('source', '')])))}",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def _latin1(text: str) -> str:
    """The built-in PDF fonts only cover Latin-1; replace other characters instead of failing."""
    replacements = {"\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                    "\u2022": "-", "\u2265": ">=", "\u2264": "<=", "\u2026": "..."}
    for a, b in replacements.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def _title(name: str) -> str:
    """Game titles in non-Latin scripts (e.g. Chinese) cannot be drawn with the built-in fonts."""
    return name if _latin1(name) == name else "(title in non-Latin script)"


def report_pdf(plan: dict[str, Any]) -> bytes:
    """A short launch plan report: prediction, factors, actions with sources, timeline, similar games."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    def heading(text: str, size: int = 13) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", size)
        pdf.multi_cell(width, 7, _latin1(text), new_x="LMARGIN", new_y="NEXT")

    def para(text: str, size: int = 10, style: str = "") -> None:
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(width, 5, _latin1(text), new_x="LMARGIN", new_y="NEXT")

    pred = plan["prediction"]
    heading(f"Steam launch plan: {plan['game_name']}", 16)
    para(f"Created {plan['created_at'][:10]}  |  plan id {plan['id']}", 8)
    heading("Prediction")
    para(f"Success probability: {pred['success_probability']:.0%}, {OUTLOOK_LABELS[pred['risk_level']]} "
         f"(2023 average {pred['recent_base_rate']:.0%}, success threshold {pred['decision_threshold']:.0%}). "
         f"{SUCCESS_DEFINITION.capitalize()}. Market segment: {pred['segment']['name']}.")
    if plan.get("notices"):
        heading("Please note", 11)
        for n in plan["notices"]:
            para(f"- {n}", 9, "B")
    para("Main factors lowering the chance: " +
         "; ".join(f"{f['label']} = {f['value']}" for f in pred["top_negative_factors"]) + ".")
    para("Main factors raising the chance: " +
         "; ".join(f"{f['label']} = {f['value']}" for f in pred["top_positive_factors"]) + ".")
    heading(plan["plan"]["headline"])
    para(plan["plan"]["summary"])
    sources = {s["number"]: s for s in plan.get("sources", [])}
    for i, action in enumerate(plan["plan"]["actions"], 1):
        heading(f"{i}. {action['title']}", 11)
        para(f"Why: {action['why']}")
        para(action["what_to_do"])
        cited = [sources[n] for n in action.get("sources", []) if n in sources]
        if cited:
            para("Sources: " + "; ".join(f"[{s['number']}] {s['title']} - {s['url']}" for s in cited), 8, "I")
    heading("Timeline")
    for m in plan["milestones"]:
        para(f"{m['date']}  {m['title']}. {m['detail']}", 9)
        if m.get("warning"):
            para(f"   ! {m['warning']}", 9, "B")
    if plan.get("similar_games"):
        heading("Comparable successful games")
        for g in plan["similar_games"]:
            para(f"{_title(g['name'])} ({g['release_year']}), ${g['price']:.2f}, {g['languages']} languages, "
                 f"{g['reviews']} reviews, {g['positive_ratio']:.0%} positive - {g['steam_url']}", 9)
    pdf.ln(4)
    para("Generated by Steam Launch Advisor. The probability is a statistical estimate from store metadata; "
         "it cannot see game quality or marketing, so treat it as one input to your decision.", 8, "I")
    return bytes(pdf.output())
