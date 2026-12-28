from __future__ import annotations

"""Zero-dependency local web UI prototype for ``course_recommendation.py``.

Serves a responsive single-page EN/DE interface (default: English) via Python's
built-in ``ThreadingHTTPServer``. Users can pick completed courses from a
searchable multi-select dropdown, choose topic preferences from ``topics.csv``,
apply catalogue filters, and inspect ranked course recommendations.
"""

import argparse
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .course_recommendation import (
        DEFAULT_COURSES_PATH,
        DEFAULT_EMBEDDINGS_PATH,
        DEFAULT_TOPIC_EMBEDDINGS_PATH,
        DEFAULT_TOPICS_PATH,
        _CORE_COURSE_RE,
        _parse_semester_cell,
        _resolve_topic_embeddings,
        recommend_courses,
    )
else:
    from course_recommendation import (
        DEFAULT_COURSES_PATH,
        DEFAULT_EMBEDDINGS_PATH,
        DEFAULT_TOPIC_EMBEDDINGS_PATH,
        DEFAULT_TOPICS_PATH,
        _CORE_COURSE_RE,
        _parse_semester_cell,
        _resolve_topic_embeddings,
        recommend_courses,
    )

_VALID_COURSE_CODES_CACHE: set[str] | None = None


def _get_valid_course_codes(
    embeddings_path: Path | str = DEFAULT_EMBEDDINGS_PATH,
) -> set[str]:
    """Return the set of course codes available in the embeddings archive."""
    global _VALID_COURSE_CODES_CACHE
    if _VALID_COURSE_CODES_CACHE is None:
        with np.load(embeddings_path) as data:
            _VALID_COURSE_CODES_CACHE = {str(code) for code in data["course_codes"]}
    return _VALID_COURSE_CODES_CACHE

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8501

SEMESTER_OPTIONS: list[dict[str, str]] = [
    {"value": "Fall", "label": "Fall (HWS)"},
    {"value": "Spring", "label": "Spring (FSS)"},
]

LANGUAGE_OPTIONS: list[dict[str, str]] = [
    {"value": "en", "label": "English (en)"},
    {"value": "de", "label": "German (de)"},
]

EXAM_PRESETS: list[str] = [
    "Written exam",
    "Klausur",
    "Case study",
    "Presentation",
    "Seminar",
    "Oral exam",
    "Simulation",
]

_DESCRIPTION_PREFIXES = ("Contents", "Studieninhalte")
_LEARNING_OUTCOME_PREFIXES = ("Learning outcomes", "Angestrebte Lernergebnisse")
_PREREQUISITE_PREFIXES = ("Necessary prerequisites", "Notwendige Voraussetzungen")

_SEMESTER_DISPLAY = {"fall": "Fall", "spring": "Spring"}

_MISSING_PREFERENCE_MSG = (
    "Please select at least one elective course (non-CC/BE) "
    "or at least one topic of interest."
)


def _clean_text(value: object, prefixes: tuple[str, ...] = ()) -> str:
    """Normalize a CSV cell to a clean display string and strip scraped header prefixes."""
    if value is None or pd.isna(value):
        return ""

    text = str(value).replace("\u00ad", "").strip()
    if not text:
        return ""

    if prefixes:
        pattern = r"^(?:" + "|".join(re.escape(p) for p in prefixes) + r")\s*"
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    if text in {"-", "–", "—"}:
        return ""

    return re.sub(r"[ \t]+", " ", text)


def _clean_ects(value: object) -> int | float | None:
    """Return an ECTS value as ``int`` (when whole), ``float``, or ``None``."""
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return int(number) if number.is_integer() else round(number, 2)


def _format_semester_list(value: object) -> list[str]:
    """Convert a raw CSV ``Semester`` cell into sorted display labels."""
    parsed = _parse_semester_cell(value)
    ordered = [
        _SEMESTER_DISPLAY.get(sem, sem.title())
        for sem in ("spring", "fall")
        if sem in parsed
    ]
    extras = sorted(
        _SEMESTER_DISPLAY.get(sem, sem.title())
        for sem in parsed
        if sem not in ("spring", "fall")
    )
    return ordered + extras


def _build_metadata(
    courses_path: Path | str = DEFAULT_COURSES_PATH,
    topics_path: Path | str = DEFAULT_TOPICS_PATH,
) -> dict[str, Any]:
    """Load catalogue courses, topics, and filter options for the UI."""
    courses_df = pd.read_csv(courses_path)

    courses: list[dict[str, Any]] = []
    for _, row in courses_df.iterrows():
        code = str(row.get("Course Code", "")).strip()
        name = str(row.get("Course Name", "")).strip()
        courses.append(
            {
                "code": code,
                "name": name,
                "ects": _clean_ects(row.get("ECTS")),
                "semester": _format_semester_list(row.get("Semester")),
                "is_core": bool(_CORE_COURSE_RE.search(code)),
            }
        )

    ects_values = sorted(
        {
            _clean_ects(val)
            for val in courses_df["ECTS"].dropna().tolist()
            if _clean_ects(val) is not None
        }
    )

    topics: list[dict[str, Any]] = []
    topics_file = Path(topics_path)
    if topics_file.exists():
        topics_df = pd.read_csv(topics_file)
        for _, row in topics_df.iterrows():
            if pd.isna(row.get("topic_id")) or pd.isna(row.get("topic_names")):
                continue
            num_raw = row.get("num_courses")
            topics.append(
                {
                    "id": int(row["topic_id"]),
                    "name": str(row["topic_names"]).strip(),
                    "num_courses": int(num_raw) if pd.notna(num_raw) else 0,
                }
            )
        topics.sort(key=lambda item: item["name"].lower())

    return {
        "courses": courses,
        "topics": topics,
        "ects_options": ects_values,
        "semester_options": SEMESTER_OPTIONS,
        "language_options": LANGUAGE_OPTIONS,
        "exam_presets": EXAM_PRESETS,
    }


def _format_recommendations(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert the recommendation DataFrame into strictly JSON-safe dicts."""
    results: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        similarity_raw = row.get("Similarity")
        similarity = (
            float(similarity_raw)
            if similarity_raw is not None and pd.notna(similarity_raw)
            else 0.0
        )

        link_raw = _clean_text(row.get("Link"))
        link = link_raw if link_raw.startswith(("https://", "http://")) else ""

        results.append(
            {
                "rank": rank,
                "course_code": _clean_text(row.get("Course Code")),
                "course_name": _clean_text(row.get("Course Name")),
                "similarity": similarity,
                "ects": _clean_ects(row.get("ECTS")),
                "semester": _format_semester_list(row.get("Semester")),
                "language": _clean_text(row.get("Language")),
                "lecturer": _clean_text(row.get("Lecturer")),
                "responsible": _clean_text(row.get("Responsible")),
                "exam": _clean_text(row.get("Exam")),
                "link": link,
                "description": _clean_text(
                    row.get("Description"), _DESCRIPTION_PREFIXES
                ),
                # Note: scraped CSV stores learning outcomes in 'Prerequisites'
                # and necessary prerequisites in 'Recommended'.
                "learning_outcomes": _clean_text(
                    row.get("Prerequisites"), _LEARNING_OUTCOME_PREFIXES
                ),
                "prerequisites": _clean_text(
                    row.get("Recommended"), _PREREQUISITE_PREFIXES
                ),
            }
        )
    return results


def _normalize_str_list(value: object) -> list[str]:
    """Extract a list of trimmed non-empty strings from a JSON payload value."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
    return []


def _normalize_ects_list(value: object) -> list[float] | None:
    """Parse ECTS filter values from a JSON payload into floats or ``None``."""
    if value is None:
        return None
    raw_items = value if isinstance(value, list) else [value]
    result: list[float] = []
    for item in raw_items:
        if item is None or item == "" or isinstance(item, bool):
            continue
        result.append(float(item))
    return result if result else None


def _normalize_topics_list(value: object) -> list[int | str] | None:
    """Parse topic IDs or names from a JSON payload into a clean list or ``None``."""
    if value is None:
        return None
    raw_items = value if isinstance(value, list) else [value]
    result: list[int | str] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise TypeError("Topic identifiers cannot be booleans.")
        if isinstance(item, int):
            result.append(item)
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            try:
                result.append(int(text))
            except ValueError:
                result.append(text)
    return result if result else None


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MMM Course Recommender</title>
  <style>
    :root {
      --navy: #0f2942;
      --navy-light: #1a3f63;
      --navy-soft: #e8eef5;
      --accent: #1d6fa5;
      --accent-hover: #155885;
      --bg: #f5f7fa;
      --card: #ffffff;
      --border: #dde3ec;
      --border-strong: #c4cfde;
      --text: #1c2735;
      --muted: #5a697c;
      --success: #1b7f5a;
      --warn-bg: #fff8e6;
      --warn-border: #f0cf7b;
      --warn-text: #7a5700;
      --error-bg: #fdf1f1;
      --error-border: #eab3b3;
      --error-text: #8b2020;
      --radius: 12px;
      --radius-sm: 8px;
      --shadow: 0 2px 10px rgba(15, 41, 66, 0.06);
      --shadow-lg: 0 12px 30px rgba(15, 41, 66, 0.14);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    header {
      background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
      color: #ffffff;
      padding: 20px 28px;
      box-shadow: 0 2px 12px rgba(15, 41, 66, 0.18);
    }

    .header-inner {
      max-width: 1380px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-badge {
      width: 54px;
      height: 54px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.16);
      border: 1px solid rgba(255, 255, 255, 0.25);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 14px;
      letter-spacing: 0.04em;
      white-space: nowrap;
      flex-shrink: 0;
    }

    header h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }

    header p {
      margin: 2px 0 0;
      font-size: 13px;
      color: rgba(255, 255, 255, 0.82);
    }

    .header-right {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .header-stat {
      font-size: 12px;
      color: rgba(255, 255, 255, 0.88);
      background: rgba(255, 255, 255, 0.12);
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.18);
    }

    .lang-switch {
      display: inline-flex;
      align-items: center;
      padding: 3px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.12);
      border: 1px solid rgba(255, 255, 255, 0.22);
      gap: 2px;
    }

    .lang-btn {
      border: none;
      background: transparent;
      color: rgba(255, 255, 255, 0.86);
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.04em;
      padding: 4px 10px;
      border-radius: 999px;
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }

    .lang-btn:hover {
      color: #ffffff;
    }

    .lang-btn.active {
      background: #ffffff;
      color: var(--navy);
    }

    .layout {
      max-width: 1380px;
      margin: 24px auto;
      padding: 0 24px 40px;
      display: grid;
      grid-template-columns: minmax(340px, 430px) 1fr;
      gap: 24px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .layout {
        grid-template-columns: 1fr;
        padding: 0 16px 32px;
      }
    }

    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 20px;
      position: sticky;
      top: 20px;
    }

    @media (max-width: 960px) {
      .sidebar {
        position: static;
      }
    }

    .section-header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 10px;
    }

    .section-title {
      font-size: 14px;
      font-weight: 700;
      color: var(--navy);
      margin: 0;
    }

    .section-meta {
      font-size: 12px;
      color: var(--muted);
    }

    .link-btn {
      background: none;
      border: none;
      color: var(--accent);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      padding: 0;
    }

    .link-btn:hover {
      text-decoration: underline;
    }

    /* Searchable Multi-Select Dropdown */
    .dropdown-wrapper {
      position: relative;
    }

    .search-box {
      position: relative;
      display: flex;
      align-items: center;
    }

    .search-box input {
      width: 100%;
      padding: 10px 36px 10px 12px;
      font-size: 13.5px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: #ffffff;
      color: var(--text);
      outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }

    .search-box input:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(29, 111, 165, 0.14);
    }

    .search-icon {
      position: absolute;
      right: 11px;
      color: var(--muted);
      pointer-events: none;
      font-size: 14px;
    }

    .dropdown-list {
      display: none;
      position: absolute;
      top: calc(100% + 6px);
      left: 0;
      right: 0;
      max-height: 290px;
      overflow-y: auto;
      background: #ffffff;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      box-shadow: var(--shadow-lg);
      z-index: 40;
    }

    .dropdown-list.open {
      display: block;
    }

    .dropdown-item {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      padding: 9px 12px;
      cursor: pointer;
      border-bottom: 1px solid #f0f3f7;
      transition: background 0.1s;
    }

    .dropdown-item:last-child {
      border-bottom: none;
    }

    .dropdown-item:hover,
    .dropdown-item.highlighted {
      background: #f0f5fa;
    }

    .dropdown-item.selected {
      background: #e7f1fa;
    }

    .dropdown-item input[type="checkbox"] {
      margin-top: 3px;
      accent-color: var(--navy);
      cursor: pointer;
      flex-shrink: 0;
    }

    .dropdown-item-body {
      flex: 1;
      min-width: 0;
    }

    .dropdown-item-top {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      font-size: 12.5px;
    }

    .dropdown-code {
      font-weight: 700;
      color: var(--navy);
    }

    .dropdown-name {
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 2px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .dropdown-empty {
      padding: 14px 12px;
      text-align: center;
      font-size: 13px;
      color: var(--muted);
    }

    .mini-badge {
      font-size: 10.5px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 999px;
      background: #eef2f6;
      color: var(--muted);
    }

    .mini-badge.core {
      background: #fef3c7;
      color: #8a5a00;
    }

    .selected-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      max-width: 100%;
      padding: 4px 8px 4px 10px;
      border-radius: 999px;
      background: var(--navy-soft);
      color: var(--navy);
      border: 1px solid #cbd9ea;
      font-size: 12px;
      font-weight: 500;
    }

    .pill-text {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 260px;
    }

    .pill.core-pill {
      background: #fff7e0;
      border-color: #f0d080;
      color: #704c00;
    }

    .pill button {
      border: none;
      background: rgba(15, 41, 66, 0.12);
      color: inherit;
      width: 17px;
      height: 17px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      cursor: pointer;
      font-size: 12px;
      line-height: 1;
      padding: 0;
      flex-shrink: 0;
    }

    .pill button:hover {
      background: rgba(15, 41, 66, 0.24);
    }

    .inline-notice {
      margin-top: 10px;
      padding: 9px 12px;
      border-radius: var(--radius-sm);
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      font-size: 12px;
    }

    .hint-text {
      font-size: 12px;
      color: var(--muted);
      margin-top: 8px;
    }

    /* Chips */
    .chip-group {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }

    .chip {
      border: 1px solid var(--border-strong);
      background: #ffffff;
      color: var(--text);
      padding: 6px 11px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.14s ease;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }

    .chip:hover {
      border-color: var(--accent);
      background: #f2f7fc;
    }

    .chip.active {
      background: var(--navy);
      border-color: var(--navy);
      color: #ffffff;
    }

    .chip .chip-count {
      font-size: 11px;
      opacity: 0.72;
    }

    .divider {
      border: 0;
      border-top: 1px solid var(--border);
      margin: 0;
    }

    .filter-block {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .filter-label {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .text-input {
      width: 100%;
      padding: 8px 11px;
      font-size: 13px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      color: var(--text);
      outline: none;
    }

    .text-input:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(29, 111, 165, 0.14);
    }

    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .slider-row input[type="range"] {
      flex: 1;
      accent-color: var(--navy);
      cursor: pointer;
    }

    .slider-badge {
      min-width: 34px;
      text-align: center;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--navy-soft);
      color: var(--navy);
      font-weight: 700;
      font-size: 13px;
    }

    .actions {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .btn-primary {
      width: 100%;
      padding: 12px 16px;
      border: none;
      border-radius: var(--radius-sm);
      background: var(--navy);
      color: #ffffff;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      transition: background 0.15s, transform 0.08s;
    }

    .btn-primary:hover:not(:disabled) {
      background: var(--accent-hover);
    }

    .btn-primary:disabled {
      opacity: 0.72;
      cursor: wait;
    }

    .btn-secondary {
      width: 100%;
      padding: 9px 14px;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: #ffffff;
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }

    .btn-secondary:hover {
      background: #f2f5f9;
      color: var(--text);
    }

    .spinner {
      width: 15px;
      height: 15px;
      border: 2px solid rgba(255, 255, 255, 0.35);
      border-top-color: #ffffff;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    /* Results Area */
    .results-area {
      display: flex;
      flex-direction: column;
      gap: 16px;
      min-width: 0;
    }

    .error-banner {
      padding: 13px 16px;
      border-radius: var(--radius-sm);
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-text);
      font-size: 13.5px;
      font-weight: 500;
    }

    .summary-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 14px 18px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      font-size: 13.5px;
    }

    .summary-main {
      font-weight: 700;
      color: var(--navy);
    }

    .summary-sub {
      font-size: 12.5px;
      color: var(--muted);
    }

    .empty-state {
      background: var(--card);
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius);
      padding: 46px 28px;
      text-align: center;
      color: var(--muted);
    }

    .empty-state h2 {
      margin: 0 0 8px;
      font-size: 18px;
      color: var(--navy);
    }

    .empty-state p {
      margin: 0 auto;
      max-width: 500px;
      font-size: 14px;
    }

    .course-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      transition: border-color 0.15s;
    }

    .course-card:hover {
      border-color: var(--border-strong);
    }

    .card-top {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }

    @media (max-width: 600px) {
      .card-top {
        flex-direction: column;
      }
    }

    .card-heading {
      display: flex;
      align-items: flex-start;
      gap: 12px;
      min-width: 0;
    }

    .rank-badge {
      flex-shrink: 0;
      width: 34px;
      height: 34px;
      border-radius: 9px;
      background: var(--navy);
      color: #ffffff;
      font-weight: 700;
      font-size: 13.5px;
      display: grid;
      place-items: center;
    }

    .course-code-line {
      font-size: 12.5px;
      font-weight: 700;
      color: var(--accent);
      letter-spacing: 0.01em;
    }

    .course-title {
      margin: 2px 0 0;
      font-size: 16.5px;
      font-weight: 700;
      color: var(--text);
      line-height: 1.3;
    }

    .similarity-box {
      min-width: 140px;
      text-align: right;
      flex-shrink: 0;
    }

    @media (max-width: 600px) {
      .similarity-box {
        width: 100%;
        text-align: left;
      }
    }

    .similarity-value {
      font-size: 15px;
      font-weight: 700;
      color: var(--navy);
    }

    .similarity-label {
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .progress-track {
      height: 7px;
      background: #e9eff5;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 5px;
    }

    .progress-fill {
      height: 100%;
      background: linear-gradient(90deg, var(--accent) 0%, var(--success) 100%);
      border-radius: 999px;
    }

    .meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }

    .meta-chip {
      font-size: 12px;
      color: var(--text);
      background: #f2f5f9;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 3px 9px;
    }

    .meta-chip strong {
      color: var(--navy);
      font-weight: 600;
    }

    details.course-details {
      border-top: 1px solid #edf1f6;
      padding-top: 10px;
    }

    details.course-details summary {
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      color: var(--accent);
      user-select: none;
      list-style: none;
    }

    details.course-details summary::-webkit-details-marker {
      display: none;
    }

    details.course-details summary::before {
      content: "▸ ";
      display: inline-block;
      transition: transform 0.15s;
    }

    details.course-details[open] summary::before {
      transform: rotate(90deg);
    }

    .details-body {
      margin-top: 10px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      font-size: 13px;
      color: #334155;
    }

    .details-section h4 {
      margin: 0 0 3px;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--navy);
    }

    .details-section p {
      margin: 0;
      white-space: pre-line;
    }

    .catalog-link {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      align-self: flex-start;
      padding: 6px 11px;
      border-radius: 6px;
      background: var(--navy-soft);
      color: var(--navy);
      font-size: 12.5px;
      font-weight: 600;
      text-decoration: none;
    }

    .catalog-link:hover {
      background: #dae5f2;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <div class="brand-badge">MMM</div>
        <div>
          <h1 id="headerTitle">Course Recommendations</h1>
          <p id="headerSubtitle">Personalized suggestions based on completed courses, interests &amp; filters</p>
        </div>
      </div>
      <div class="header-right">
        <div class="header-stat" id="headerStat">Loading module catalogue …</div>
        <div class="lang-switch" id="langSwitch" role="group" aria-label="Language switch">
          <button type="button" class="lang-btn active" data-lang="en" aria-pressed="true">EN</button>
          <button type="button" class="lang-btn" data-lang="de" aria-pressed="false">DE</button>
        </div>
      </div>
    </div>
  </header>

  <main class="layout">
    <aside class="sidebar">
      <section class="panel">
        <div class="section-header">
          <h2 class="section-title" id="coursesTitle">1. Completed Courses</h2>
          <button type="button" class="link-btn" id="clearCoursesBtn" style="display:none;">Clear all</button>
        </div>

        <div class="dropdown-wrapper" id="courseDropdownWrapper">
          <div class="search-box">
            <input
              type="text"
              id="courseSearchInput"
              placeholder="Search course name or code (e.g. ACC 540, Python)..."
              autocomplete="off"
              aria-label="Search completed courses"
              aria-expanded="false"
              aria-controls="courseDropdownList"
            >
            <span class="search-icon">⌕</span>
          </div>
          <div class="dropdown-list" id="courseDropdownList" role="listbox" aria-multiselectable="true"></div>
        </div>

        <div class="hint-text" id="courseCounter">0 selected (0 electives)</div>
        <div class="selected-pills" id="selectedCoursesPills"></div>
        <div class="inline-notice" id="coreOnlyWarning" style="display:none;">
          You have only selected core courses (CC/BE) so far. They do not count toward your preference profile – please add at least one elective course or a topic.
        </div>
      </section>

      <section class="panel">
        <div class="section-header">
          <h2 class="section-title" id="topicsTitle">2. Interests (Topics)</h2>
          <button type="button" class="link-btn" id="clearTopicsBtn" style="display:none;">Reset</button>
        </div>
        <div class="chip-group" id="topicsContainer"></div>
        <div class="hint-text" id="topicCounter">0 topics selected · Optional if electives are selected</div>
      </section>

      <section class="panel" style="display:flex; flex-direction:column; gap:16px;">
        <div class="section-header" style="margin-bottom:0;">
          <h2 class="section-title" id="filtersTitle">3. Filters &amp; Count</h2>
        </div>

        <div class="filter-block">
          <span class="filter-label" id="semesterLabel">Semester</span>
          <div class="chip-group" id="semesterContainer"></div>
        </div>

        <div class="filter-block">
          <span class="filter-label" id="ectsLabel">ECTS</span>
          <div class="chip-group" id="ectsContainer"></div>
        </div>

        <div class="filter-block">
          <span class="filter-label" id="languageLabel">Language</span>
          <div class="chip-group" id="languageContainer"></div>
        </div>

        <div class="filter-block">
          <span class="filter-label" id="examLabel">Exam format</span>
          <div class="chip-group" id="examPresetsContainer"></div>
          <input
            type="text"
            class="text-input"
            id="examCustomInput"
            placeholder="Additional terms, comma-separated (e.g. Written exam, Klausur)"
          >
        </div>

        <div class="filter-block">
          <div class="filter-label">
            <span id="topNLabel">Number of recommendations</span>
            <span class="slider-badge" id="topNValue">5</span>
          </div>
          <div class="slider-row">
            <span style="font-size:12px;color:var(--muted);">1</span>
            <input type="range" id="topNSlider" min="1" max="25" value="5">
            <span style="font-size:12px;color:var(--muted);">25</span>
          </div>
        </div>

        <hr class="divider">

        <div class="actions">
          <button type="button" class="btn-primary" id="submitBtn">Get Recommendations</button>
          <button type="button" class="btn-secondary" id="resetAllBtn">Reset all</button>
        </div>
      </section>
    </aside>

    <section class="results-area" id="resultsArea"></section>
  </main>

  <script>
    // UI translations for the EN (default) / DE language switch
    const TRANSLATIONS = {
      en: {
        pageTitle: "MMM Course Recommender",
        headerTitle: "Course Recommendations",
        headerSubtitle: "Personalized suggestions based on completed courses, interests & filters",
        headerLoading: "Loading module catalogue …",
        headerError: "Load error",
        headerStat: (courses, topics) => `${courses} courses · ${topics} topics`,
        coursesTitle: "1. Completed Courses",
        clearAll: "Clear all",
        searchPlaceholder: "Search course name or code (e.g. ACC 540, Python)...",
        searchAria: "Search completed courses",
        dropdownEmpty: "No matching courses found.",
        courseCounter: (total, electives) =>
          `${total} selected (${electives} ${electives === 1 ? "elective" : "electives"})`,
        removeAria: (code) => `Remove ${code}`,
        coreOnlyWarning:
          "You have only selected core courses (CC/BE) so far. They do not count toward your preference profile – please add at least one elective course or a topic.",
        topicsTitle: "2. Interests (Topics)",
        reset: "Reset",
        topicCounterEmpty: "0 topics selected · Optional if electives are selected",
        topicCounter: (n) => `${n} ${n === 1 ? "topic" : "topics"} selected`,
        filtersTitle: "3. Filters & Count",
        semesterLabel: "Semester",
        ectsLabel: "ECTS",
        languageLabel: "Language",
        languageLabels: { en: "English (en)", de: "German (de)" },
        examLabel: "Exam format",
        examPlaceholder: "Additional terms, comma-separated (e.g. Written exam, Klausur)",
        topNLabel: "Number of recommendations",
        submit: "Get Recommendations",
        submitLoading: "Calculating recommendations …",
        resetAll: "Reset all",
        initialTitle: "Ready for your course recommendations",
        initialBody:
          'Select already completed courses in the searchable dropdown and/or pick topics of interest on the left, set optional filters, and click <strong>“Get Recommendations”</strong>. Courses marked as “no offering”, “not offered”, or “kein Angebot” are automatically excluded.',
        resetTitle: "Selection reset",
        resetBody:
          'Select courses and/or topics again and click <strong>“Get Recommendations”</strong>.',
        noMatchesTitle: "No matching courses found",
        noMatchesBody:
          "No available courses remain with the current filters. Remove some filters and try again.",
        recCount: (n) => `${n} ${n === 1 ? "recommendation" : "recommendations"}`,
        basisLabel: (electives, topics) => {
          const parts = [];
          if (electives > 0) parts.push(`${electives} ${electives === 1 ? "elective" : "electives"}`);
          if (topics > 0) parts.push(`${topics} ${topics === 1 ? "topic" : "topics"}`);
          return parts.length > 0 ? `Basis: ${parts.join(" & ")}` : "";
        },
        similarityLabel: "Similarity",
        formatPct: (pct) => `${pct.toFixed(1)}%`,
        chipEcts: "ECTS",
        chipSemester: "Semester",
        chipLanguage: "Language",
        chipLecturer: "Lecturer",
        chipExam: "Exam",
        detailsSummary: "Details &amp; Module Catalogue",
        detailsContents: "Contents",
        detailsOutcomes: "Learning outcomes",
        detailsPrerequisites: "Prerequisites",
        catalogLink: "Open in module catalogue ↗",
        errMissingPrefs:
          "Please select at least one elective course (non-CC/BE) or at least one topic of interest.",
        errGeneric: "An error occurred while calculating recommendations.",
        errConnection:
          "Connection to the local server failed. Is course_recommendation_ui.py still running?",
        errMetadata: "Could not load course and topic data.",
      },
      de: {
        pageTitle: "MMM Kurs-Empfehlungen",
        headerTitle: "Kurs-Empfehlungen",
        headerSubtitle: "Personalisierte Vorschläge basierend auf belegten Kursen, Interessen & Filtern",
        headerLoading: "Lade Modulkatalog …",
        headerError: "Ladefehler",
        headerStat: (courses, topics) => `${courses} Kurse · ${topics} Topics`,
        coursesTitle: "1. Bereits belegte Kurse",
        clearAll: "Alle entfernen",
        searchPlaceholder: "Kursname oder Kurscode suchen (z. B. ACC 540, Python)...",
        searchAria: "Belegte Kurse suchen",
        dropdownEmpty: "Keine passenden Kurse gefunden.",
        courseCounter: (total, electives) =>
          `${total} ausgewählt (davon ${electives} ${electives === 1 ? "Elective" : "Electives"})`,
        removeAria: (code) => `${code} entfernen`,
        coreOnlyWarning:
          "Du hast bisher nur Core-Kurse (CC/BE) ausgewählt. Diese fließen nicht in das Präferenzprofil ein – wähle bitte zusätzlich mindestens einen Wahlkurs oder ein Topic aus.",
        topicsTitle: "2. Interessen (Topics)",
        reset: "Zurücksetzen",
        topicCounterEmpty: "0 Topics ausgewählt · Optional, falls Electives gewählt wurden",
        topicCounter: (n) => `${n} ${n === 1 ? "Topic" : "Topics"} ausgewählt`,
        filtersTitle: "3. Filter & Anzahl",
        semesterLabel: "Semester",
        ectsLabel: "ECTS",
        languageLabel: "Sprache",
        languageLabels: { en: "Englisch (en)", de: "Deutsch (de)" },
        examLabel: "Prüfungsform",
        examPlaceholder: "Weitere Begriffe, kommagetrennt (z. B. Written exam, Klausur)",
        topNLabel: "Anzahl Empfehlungen",
        submit: "Empfehlungen berechnen",
        submitLoading: "Berechne Empfehlungen …",
        resetAll: "Alles zurücksetzen",
        initialTitle: "Bereit für deine Kursempfehlungen",
        initialBody:
          'Wähle links bereits belegte Kurse im durchsuchbaren Dropdown und/oder interessante Topics aus, setze bei Bedarf Filter und klicke auf <strong>„Empfehlungen berechnen“</strong>. Kurse mit dem Vermerk „no offering“, „not offered“ oder „kein Angebot“ werden automatisch ausgeschlossen.',
        resetTitle: "Auswahl zurückgesetzt",
        resetBody:
          'Wähle erneut Kurse und/oder Topics aus und klicke auf <strong>„Empfehlungen berechnen“</strong>.',
        noMatchesTitle: "Keine passenden Kurse gefunden",
        noMatchesBody:
          "Mit den aktuellen Filtern bleiben keine verfügbaren Kurse übrig. Entferne einzelne Filter und versuche es erneut.",
        recCount: (n) => `${n} ${n === 1 ? "Empfehlung" : "Empfehlungen"}`,
        basisLabel: (electives, topics) => {
          const parts = [];
          if (electives > 0) parts.push(`${electives} ${electives === 1 ? "Elective" : "Electives"}`);
          if (topics > 0) parts.push(`${topics} ${topics === 1 ? "Topic" : "Topics"}`);
          return parts.length > 0 ? `Basis: ${parts.join(" & ")}` : "";
        },
        similarityLabel: "Ähnlichkeit",
        formatPct: (pct) => `${pct.toFixed(1).replace(".", ",")} %`,
        chipEcts: "ECTS",
        chipSemester: "Semester",
        chipLanguage: "Sprache",
        chipLecturer: "Dozent:in",
        chipExam: "Prüfung",
        detailsSummary: "Details &amp; Modulkatalog",
        detailsContents: "Inhalte",
        detailsOutcomes: "Lernergebnisse",
        detailsPrerequisites: "Voraussetzungen",
        catalogLink: "Im Modulkatalog öffnen ↗",
        errMissingPrefs:
          "Bitte wähle mindestens einen Wahlkurs (Elective, kein CC/BE-Kernkurs) oder mindestens ein Interessengebiet (Topic) aus.",
        errGeneric: "Es ist ein Fehler bei der Berechnung aufgetreten.",
        errConnection:
          "Verbindung zum lokalen Server fehlgeschlagen. Läuft course_recommendation_ui.py noch?",
        errMetadata: "Die Kurs- und Topic-Daten konnten nicht geladen werden.",
      },
    };

    // Client-side UI state (preserved across EN/DE language switches)
    const state = {
      lang: "en",
      metadata: null,
      metadataError: false,
      isLoading: false,
      viewMode: "initial", // "initial" | "reset" | "results" | "error"
      lastPayload: null,
      lastError: null, // { code?: string, message?: string }
      selectedCourses: new Set(),
      selectedTopics: new Set(),
      selectedSemesters: new Set(),
      selectedEcts: new Set(),
      selectedLanguages: new Set(),
      selectedExamPresets: new Set(),
      filteredCourses: [],
      highlightedIndex: -1,
      courseMap: new Map(),
      topicMap: new Map(),
    };

    function t() {
      return TRANSLATIONS[state.lang] || TRANSLATIONS.en;
    }

    const el = {
      headerTitle: document.getElementById("headerTitle"),
      headerSubtitle: document.getElementById("headerSubtitle"),
      headerStat: document.getElementById("headerStat"),
      langSwitch: document.getElementById("langSwitch"),
      coursesTitle: document.getElementById("coursesTitle"),
      searchInput: document.getElementById("courseSearchInput"),
      dropdownWrapper: document.getElementById("courseDropdownWrapper"),
      dropdownList: document.getElementById("courseDropdownList"),
      courseCounter: document.getElementById("courseCounter"),
      selectedCoursesPills: document.getElementById("selectedCoursesPills"),
      clearCoursesBtn: document.getElementById("clearCoursesBtn"),
      coreOnlyWarning: document.getElementById("coreOnlyWarning"),
      topicsTitle: document.getElementById("topicsTitle"),
      topicsContainer: document.getElementById("topicsContainer"),
      topicCounter: document.getElementById("topicCounter"),
      clearTopicsBtn: document.getElementById("clearTopicsBtn"),
      filtersTitle: document.getElementById("filtersTitle"),
      semesterLabel: document.getElementById("semesterLabel"),
      ectsLabel: document.getElementById("ectsLabel"),
      languageLabel: document.getElementById("languageLabel"),
      examLabel: document.getElementById("examLabel"),
      topNLabel: document.getElementById("topNLabel"),
      semesterContainer: document.getElementById("semesterContainer"),
      ectsContainer: document.getElementById("ectsContainer"),
      languageContainer: document.getElementById("languageContainer"),
      examPresetsContainer: document.getElementById("examPresetsContainer"),
      examCustomInput: document.getElementById("examCustomInput"),
      topNSlider: document.getElementById("topNSlider"),
      topNValue: document.getElementById("topNValue"),
      submitBtn: document.getElementById("submitBtn"),
      resetAllBtn: document.getElementById("resetAllBtn"),
      resultsArea: document.getElementById("resultsArea"),
    };

    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function safeUrl(url) {
      if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
        return url;
      }
      return "";
    }

    function renderHeaderStat() {
      const tr = t();
      if (state.metadata) {
        el.headerStat.textContent = tr.headerStat(
          state.metadata.courses.length,
          state.metadata.topics.length
        );
      } else if (state.metadataError) {
        el.headerStat.textContent = tr.headerError;
      } else {
        el.headerStat.textContent = tr.headerLoading;
      }
    }

    function applyStaticTexts() {
      const tr = t();
      document.documentElement.lang = state.lang;
      document.title = tr.pageTitle;
      el.headerTitle.textContent = tr.headerTitle;
      el.headerSubtitle.textContent = tr.headerSubtitle;
      el.coursesTitle.textContent = tr.coursesTitle;
      el.clearCoursesBtn.textContent = tr.clearAll;
      el.searchInput.placeholder = tr.searchPlaceholder;
      el.searchInput.setAttribute("aria-label", tr.searchAria);
      el.coreOnlyWarning.textContent = tr.coreOnlyWarning;
      el.topicsTitle.textContent = tr.topicsTitle;
      el.clearTopicsBtn.textContent = tr.reset;
      el.filtersTitle.textContent = tr.filtersTitle;
      el.semesterLabel.textContent = tr.semesterLabel;
      el.ectsLabel.textContent = tr.ectsLabel;
      el.languageLabel.textContent = tr.languageLabel;
      el.examLabel.textContent = tr.examLabel;
      el.examCustomInput.placeholder = tr.examPlaceholder;
      el.topNLabel.textContent = tr.topNLabel;
      el.resetAllBtn.textContent = tr.resetAll;
      setLoading(state.isLoading);

      el.langSwitch.querySelectorAll(".lang-btn").forEach((btn) => {
        const isActive = btn.dataset.lang === state.lang;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-pressed", String(isActive));
      });
    }

    function setLanguage(lang) {
      if (!TRANSLATIONS[lang] || lang === state.lang) return;
      state.lang = lang;
      applyStaticTexts();
      renderHeaderStat();
      renderSelectedCourses();
      if (isCourseListOpen()) renderDropdown();
      renderTopics();
      renderFilters();
      renderCurrentView();
    }

    // Searchable multi-select dropdown for completed courses
    function isCourseListOpen() {
      return el.dropdownList.classList.contains("open");
    }

    function openDropdown() {
      el.dropdownList.classList.add("open");
      el.searchInput.setAttribute("aria-expanded", "true");
      renderDropdown();
    }

    function closeDropdown() {
      el.dropdownList.classList.remove("open");
      el.searchInput.setAttribute("aria-expanded", "false");
      state.highlightedIndex = -1;
    }

    function filterCourses(query) {
      const all = state.metadata ? state.metadata.courses : [];
      const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
      if (tokens.length === 0) return all;
      return all.filter((c) => {
        const haystack = (c.code + " " + c.name).toLowerCase();
        return tokens.every((tok) => haystack.includes(tok));
      });
    }

    function renderDropdown(scrollToHighlighted = false) {
      const prevScrollTop = el.dropdownList.scrollTop;
      state.filteredCourses = filterCourses(el.searchInput.value);
      if (state.highlightedIndex >= state.filteredCourses.length) {
        state.highlightedIndex = state.filteredCourses.length - 1;
      }

      if (state.filteredCourses.length === 0) {
        el.dropdownList.innerHTML = `<div class="dropdown-empty">${escapeHtml(t().dropdownEmpty)}</div>`;
        return;
      }

      el.dropdownList.innerHTML = state.filteredCourses
        .map((c, idx) => {
          const isSelected = state.selectedCourses.has(c.code);
          const isHighlighted = idx === state.highlightedIndex;
          const classes = ["dropdown-item"];
          if (isSelected) classes.push("selected");
          if (isHighlighted) classes.push("highlighted");
          const ectsBadge = c.ects !== null ? `<span class="mini-badge">${escapeHtml(c.ects)} ECTS</span>` : "";
          const coreBadge = c.is_core ? '<span class="mini-badge core">Core</span>' : "";
          return `
            <div class="${classes.join(" ")}" role="option" aria-selected="${isSelected}" data-code="${escapeHtml(c.code)}" data-idx="${idx}">
              <input type="checkbox" ${isSelected ? "checked" : ""} tabindex="-1" aria-hidden="true">
              <div class="dropdown-item-body">
                <div class="dropdown-item-top">
                  <span class="dropdown-code">${escapeHtml(c.code)}</span>
                  ${ectsBadge}
                  ${coreBadge}
                </div>
                <div class="dropdown-name">${escapeHtml(c.name)}</div>
              </div>
            </div>
          `;
        })
        .join("");

      el.dropdownList.scrollTop = prevScrollTop;
      if (scrollToHighlighted && state.highlightedIndex >= 0) {
        const activeEl = el.dropdownList.querySelector(`[data-idx="${state.highlightedIndex}"]`);
        if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
      }
    }

    function toggleCourse(code) {
      if (state.selectedCourses.has(code)) {
        state.selectedCourses.delete(code);
      } else {
        state.selectedCourses.add(code);
      }
      renderSelectedCourses();
      renderDropdown();
    }

    function renderSelectedCourses() {
      const tr = t();
      const codes = Array.from(state.selectedCourses);
      let electivesCount = 0;
      for (const code of codes) {
        const info = state.courseMap.get(code);
        if (info && !info.is_core) electivesCount += 1;
      }

      el.courseCounter.textContent = tr.courseCounter(codes.length, electivesCount);
      el.clearCoursesBtn.style.display = codes.length > 0 ? "inline" : "none";
      el.coreOnlyWarning.style.display =
        codes.length > 0 && electivesCount === 0 && state.selectedTopics.size === 0 ? "block" : "none";

      el.selectedCoursesPills.innerHTML = codes
        .map((code) => {
          const info = state.courseMap.get(code);
          const label = info ? `${info.code} – ${info.name}` : code;
          const coreClass = info && info.is_core ? " core-pill" : "";
          return `
            <span class="pill${coreClass}" title="${escapeHtml(label)}">
              <span class="pill-text">${escapeHtml(info ? info.code : code)}</span>
              <button type="button" data-remove-course="${escapeHtml(code)}" aria-label="${escapeHtml(tr.removeAria(code))}">×</button>
            </span>
          `;
        })
        .join("");
    }

    // Topic and filter toggle chip rendering
    function renderTopics() {
      const tr = t();
      const topics = state.metadata ? state.metadata.topics : [];
      el.topicsContainer.innerHTML = topics
        .map((topic) => {
          const active = state.selectedTopics.has(topic.id) ? " active" : "";
          return `
            <button type="button" class="chip${active}" data-topic-id="${topic.id}">
              <span>${escapeHtml(topic.name)}</span>
              <span class="chip-count">(${topic.num_courses})</span>
            </button>
          `;
        })
        .join("");

      const count = state.selectedTopics.size;
      el.topicCounter.textContent = count === 0 ? tr.topicCounterEmpty : tr.topicCounter(count);
      el.clearTopicsBtn.style.display = count > 0 ? "inline" : "none";
      renderSelectedCourses();
    }

    function renderToggleChips(container, options, selectedSet, attrName) {
      container.innerHTML = options
        .map((opt) => {
          const val = typeof opt === "object" ? opt.value : opt;
          const label = typeof opt === "object" ? opt.label : `${opt}`;
          const active = selectedSet.has(val) ? " active" : "";
          return `<button type="button" class="chip${active}" data-${attrName}="${escapeHtml(val)}">${escapeHtml(label)}</button>`;
        })
        .join("");
    }

    function renderFilters() {
      if (!state.metadata) return;
      const tr = t();
      renderToggleChips(el.semesterContainer, state.metadata.semester_options, state.selectedSemesters, "semester");
      renderToggleChips(
        el.ectsContainer,
        state.metadata.ects_options.map((v) => ({ value: String(v), label: `${v} ECTS` })),
        state.selectedEcts,
        "ects"
      );
      const localizedLangOptions = state.metadata.language_options.map((opt) => ({
        value: opt.value,
        label: tr.languageLabels[opt.value] || opt.label,
      }));
      renderToggleChips(el.languageContainer, localizedLangOptions, state.selectedLanguages, "language");
      renderToggleChips(el.examPresetsContainer, state.metadata.exam_presets, state.selectedExamPresets, "exam");
    }

    function setLoading(isLoading) {
      state.isLoading = isLoading;
      const tr = t();
      el.submitBtn.disabled = isLoading;
      el.submitBtn.innerHTML = isLoading
        ? `<span class="spinner"></span> ${escapeHtml(tr.submitLoading)}`
        : escapeHtml(tr.submit);
    }

    function resolveErrorMessage(errObj) {
      const tr = t();
      if (!errObj) return tr.errGeneric;
      if (errObj.code === "missing_preferences") return tr.errMissingPrefs;
      if (errObj.code === "connection") return tr.errConnection;
      if (errObj.code === "metadata") return tr.errMetadata;
      return errObj.message || tr.errGeneric;
    }

    function showError(errObj) {
      state.viewMode = "error";
      state.lastError = errObj;
      el.resultsArea.innerHTML = `<div class="error-banner" role="alert">${escapeHtml(resolveErrorMessage(errObj))}</div>`;
    }

    function renderCurrentView() {
      const tr = t();
      if (state.viewMode === "results" && state.lastPayload) {
        renderResults(state.lastPayload);
        return;
      }
      if (state.viewMode === "error" && state.lastError) {
        showError(state.lastError);
        return;
      }
      if (state.viewMode === "reset") {
        el.resultsArea.innerHTML = `
          <div class="empty-state">
            <h2>${escapeHtml(tr.resetTitle)}</h2>
            <p>${tr.resetBody}</p>
          </div>
        `;
        return;
      }
      el.resultsArea.innerHTML = `
        <div class="empty-state">
          <h2>${escapeHtml(tr.initialTitle)}</h2>
          <p>${tr.initialBody}</p>
        </div>
      `;
    }

    function renderResults(payload) {
      const tr = t();
      state.viewMode = "results";
      state.lastPayload = payload;
      const recs = payload.recommendations || [];
      const meta = payload.meta || {};
      const basisText = tr.basisLabel(meta.electives_count || 0, meta.topics_count || 0);

      const summaryHtml = `
        <div class="summary-bar">
          <span class="summary-main">${escapeHtml(tr.recCount(recs.length))}</span>
          <span class="summary-sub">${escapeHtml(basisText)}</span>
        </div>
      `;

      if (recs.length === 0) {
        el.resultsArea.innerHTML =
          summaryHtml +
          `<div class="empty-state">
            <h2>${escapeHtml(tr.noMatchesTitle)}</h2>
            <p>${escapeHtml(tr.noMatchesBody)}</p>
          </div>`;
        return;
      }

      const cardsHtml = recs
        .map((r) => {
          const pct = Math.max(0, Math.min(100, r.similarity * 100));
          const pctLabel = tr.formatPct(pct);
          const chips = [];
          if (r.ects !== null) chips.push(`<span class="meta-chip"><strong>${escapeHtml(tr.chipEcts)}:</strong> ${escapeHtml(r.ects)}</span>`);
          if (r.semester && r.semester.length) {
            chips.push(`<span class="meta-chip"><strong>${escapeHtml(tr.chipSemester)}:</strong> ${escapeHtml(r.semester.join(", "))}</span>`);
          }
          if (r.language) chips.push(`<span class="meta-chip"><strong>${escapeHtml(tr.chipLanguage)}:</strong> ${escapeHtml(r.language)}</span>`);
          if (r.lecturer) chips.push(`<span class="meta-chip"><strong>${escapeHtml(tr.chipLecturer)}:</strong> ${escapeHtml(r.lecturer)}</span>`);
          if (r.exam) chips.push(`<span class="meta-chip"><strong>${escapeHtml(tr.chipExam)}:</strong> ${escapeHtml(r.exam)}</span>`);

          const detailParts = [];
          if (r.description) {
            detailParts.push(`<div class="details-section"><h4>${escapeHtml(tr.detailsContents)}</h4><p>${escapeHtml(r.description)}</p></div>`);
          }
          if (r.learning_outcomes) {
            detailParts.push(`<div class="details-section"><h4>${escapeHtml(tr.detailsOutcomes)}</h4><p>${escapeHtml(r.learning_outcomes)}</p></div>`);
          }
          if (r.prerequisites) {
            detailParts.push(`<div class="details-section"><h4>${escapeHtml(tr.detailsPrerequisites)}</h4><p>${escapeHtml(r.prerequisites)}</p></div>`);
          }
          const url = safeUrl(r.link);
          if (url) {
            detailParts.push(
              `<a class="catalog-link" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(tr.catalogLink)}</a>`
            );
          }

          const detailsHtml =
            detailParts.length > 0
              ? `<details class="course-details">
                   <summary>${tr.detailsSummary}</summary>
                   <div class="details-body">${detailParts.join("")}</div>
                 </details>`
              : "";

          return `
            <article class="course-card">
              <div class="card-top">
                <div class="card-heading">
                  <div class="rank-badge">#${r.rank}</div>
                  <div>
                    <div class="course-code-line">${escapeHtml(r.course_code)}</div>
                    <h3 class="course-title">${escapeHtml(r.course_name)}</h3>
                  </div>
                </div>
                <div class="similarity-box">
                  <div class="similarity-value">${escapeHtml(pctLabel)}</div>
                  <div class="similarity-label">${escapeHtml(tr.similarityLabel)}</div>
                  <div class="progress-track">
                    <div class="progress-fill" style="width:${pct.toFixed(1)}%"></div>
                  </div>
                </div>
              </div>
              <div class="meta-row">${chips.join("")}</div>
              ${detailsHtml}
            </article>
          `;
        })
        .join("");

      el.resultsArea.innerHTML = summaryHtml + cardsHtml;
    }

    // API call to /api/recommend and ranked recommendation card rendering
    async function fetchRecommendations() {
      const customExamTerms = el.examCustomInput.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const examType = Array.from(new Set([...state.selectedExamPresets, ...customExamTerms]));

      const body = {
        courses_taken_codes: Array.from(state.selectedCourses),
        topics: Array.from(state.selectedTopics),
        top_n: Number(el.topNSlider.value),
        semester: Array.from(state.selectedSemesters),
        ects: Array.from(state.selectedEcts).map(Number),
        language: Array.from(state.selectedLanguages),
        exam_type: examType,
      };

      setLoading(true);
      try {
        const res = await fetch("/api/recommend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) {
          showError({ code: data.error_code || null, message: data.error || null });
          return;
        }
        renderResults(data);
      } catch (err) {
        showError({ code: "connection" });
      } finally {
        setLoading(false);
      }
    }

    function resetAll() {
      state.selectedCourses.clear();
      state.selectedTopics.clear();
      state.selectedSemesters.clear();
      state.selectedEcts.clear();
      state.selectedLanguages.clear();
      state.selectedExamPresets.clear();
      state.lastPayload = null;
      state.lastError = null;
      state.viewMode = "reset";
      el.searchInput.value = "";
      el.examCustomInput.value = "";
      el.topNSlider.value = "5";
      el.topNValue.textContent = "5";
      closeDropdown();
      renderSelectedCourses();
      renderTopics();
      renderFilters();
      renderCurrentView();
    }

    function attachEvents() {
      el.langSwitch.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-lang]");
        if (btn) setLanguage(btn.dataset.lang);
      });

      el.searchInput.addEventListener("focus", openDropdown);
      el.searchInput.addEventListener("input", () => {
        state.highlightedIndex = 0;
        openDropdown();
      });

      el.searchInput.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          if (!isCourseListOpen()) openDropdown();
          if (state.filteredCourses.length > 0) {
            state.highlightedIndex = Math.min(state.highlightedIndex + 1, state.filteredCourses.length - 1);
            renderDropdown(true);
          }
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          if (state.filteredCourses.length > 0) {
            state.highlightedIndex = Math.max(state.highlightedIndex - 1, 0);
            renderDropdown(true);
          }
        } else if (e.key === "Enter") {
          if (isCourseListOpen() && state.highlightedIndex >= 0 && state.filteredCourses[state.highlightedIndex]) {
            e.preventDefault();
            toggleCourse(state.filteredCourses[state.highlightedIndex].code);
          }
        } else if (e.key === "Escape") {
          closeDropdown();
          el.searchInput.blur();
        }
      });

      el.dropdownList.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const item = e.target.closest(".dropdown-item");
        if (item && item.dataset.code) {
          toggleCourse(item.dataset.code);
        }
      });

      document.addEventListener("click", (e) => {
        if (!el.dropdownWrapper.contains(e.target)) {
          closeDropdown();
        }
      });

      el.selectedCoursesPills.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-remove-course]");
        if (btn) {
          state.selectedCourses.delete(btn.dataset.removeCourse);
          renderSelectedCourses();
          if (isCourseListOpen()) renderDropdown();
        }
      });

      el.clearCoursesBtn.addEventListener("click", () => {
        state.selectedCourses.clear();
        renderSelectedCourses();
        if (isCourseListOpen()) renderDropdown();
      });

      el.topicsContainer.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-topic-id]");
        if (!btn) return;
        const id = Number(btn.dataset.topicId);
        if (state.selectedTopics.has(id)) state.selectedTopics.delete(id);
        else state.selectedTopics.add(id);
        renderTopics();
      });

      el.clearTopicsBtn.addEventListener("click", () => {
        state.selectedTopics.clear();
        renderTopics();
      });

      el.semesterContainer.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-semester]");
        if (!btn) return;
        const val = btn.dataset.semester;
        if (state.selectedSemesters.has(val)) state.selectedSemesters.delete(val);
        else state.selectedSemesters.add(val);
        renderFilters();
      });

      el.ectsContainer.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-ects]");
        if (!btn) return;
        const val = btn.dataset.ects;
        if (state.selectedEcts.has(val)) state.selectedEcts.delete(val);
        else state.selectedEcts.add(val);
        renderFilters();
      });

      el.languageContainer.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-language]");
        if (!btn) return;
        const val = btn.dataset.language;
        if (state.selectedLanguages.has(val)) state.selectedLanguages.delete(val);
        else state.selectedLanguages.add(val);
        renderFilters();
      });

      el.examPresetsContainer.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-exam]");
        if (!btn) return;
        const val = btn.dataset.exam;
        if (state.selectedExamPresets.has(val)) state.selectedExamPresets.delete(val);
        else state.selectedExamPresets.add(val);
        renderFilters();
      });

      el.examCustomInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          fetchRecommendations();
        }
      });

      el.topNSlider.addEventListener("input", () => {
        el.topNValue.textContent = el.topNSlider.value;
      });

      el.submitBtn.addEventListener("click", fetchRecommendations);
      el.resetAllBtn.addEventListener("click", resetAll);
    }

    async function init() {
      attachEvents();
      applyStaticTexts();
      renderHeaderStat();
      renderCurrentView();
      try {
        const res = await fetch("/api/metadata");
        if (!res.ok) throw new Error("Metadata request failed");
        state.metadata = await res.json();
        state.courseMap = new Map(state.metadata.courses.map((c) => [c.code, c]));
        state.topicMap = new Map(state.metadata.topics.map((t) => [t.id, t]));
        renderHeaderStat();
        renderTopics();
        renderFilters();
        renderSelectedCourses();
      } catch (err) {
        state.metadataError = true;
        renderHeaderStat();
        showError({ code: "metadata" });
      }
    }

    init();
  </script>
</body>
</html>
"""


class RecommendationUIHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the Course Recommendation UI and its JSON API."""

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_html(self, status: int, html: str) -> None:
        encoded = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        """Serve the single-page UI (``/``) and catalogue metadata (``/api/metadata``)."""
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_html(200, HTML_PAGE)
            return
        if path == "/api/metadata":
            try:
                self._send_json(200, _build_metadata())
            except Exception as exc:  # pragma: no cover - defensive runtime response
                self._send_json(
                    500, {"error": f"Failed to load metadata: {exc}"}
                )
            return
        self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self) -> None:
        """Handle recommendation requests via ``/api/recommend``."""
        path = self.path.split("?", 1)[0]
        if path != "/api/recommend":
            self._send_json(404, {"error": "Endpoint not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        try:
            raw_body = self.rfile.read(max(0, content_length))
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON payload must be an object."})
            return

        # Parse and normalize JSON payload fields before invoking recommend_courses
        try:
            taken_codes = _normalize_str_list(payload.get("courses_taken_codes"))
            topics = _normalize_topics_list(payload.get("topics"))
            semester = _normalize_str_list(payload.get("semester")) or None
            ects = _normalize_ects_list(payload.get("ects"))
            language = _normalize_str_list(payload.get("language")) or None
            exam_type = _normalize_str_list(payload.get("exam_type")) or None

            top_n_raw = payload.get("top_n", 5)
            if isinstance(top_n_raw, bool):
                raise TypeError("'top_n' must be an integer, not a bool.")
            top_n = max(1, min(50, int(top_n_raw)))

            recs_df = recommend_courses(
                courses_taken_codes=taken_codes,
                top_n=top_n,
                semester=semester,
                ects=ects,
                language=language,
                exam_type=exam_type,
                topics=topics,
            )
            valid_course_codes = _get_valid_course_codes()
            resolved_topics_count = len(
                _resolve_topic_embeddings(
                    topics,
                    topic_embeddings_path=DEFAULT_TOPIC_EMBEDDINGS_PATH,
                    topics_path=DEFAULT_TOPICS_PATH,
                )
            )
        except (ValueError, TypeError) as exc:
            message = str(exc)
            if "No elective courses or valid topics" in message:
                self._send_json(
                    400,
                    {
                        "error": _MISSING_PREFERENCE_MSG,
                        "error_code": "missing_preferences",
                    },
                )
                return
            self._send_json(400, {"error": message})
            return
        except Exception as exc:  # pragma: no cover - defensive runtime response
            self._send_json(500, {"error": f"Internal error: {exc}"})
            return

        unique_taken = list(dict.fromkeys(taken_codes))
        electives_count = sum(
            1
            for code in unique_taken
            if not _CORE_COURSE_RE.search(code) and code in valid_course_codes
        )
        recommendations = _format_recommendations(recs_df)
        self._send_json(
            200,
            {
                "recommendations": recommendations,
                "meta": {
                    "count": len(recommendations),
                    "taken_count": len(unique_taken),
                    "electives_count": electives_count,
                    "topics_count": resolved_topics_count,
                },
            },
        )

    # Silence default per-request stderr access logs for cleaner console output
    def log_message(self, format: str, *args: object) -> None:
        return


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> None:
    """Start the local web UI server and optionally open it in the default browser."""
    server = ThreadingHTTPServer((host, port), RecommendationUIHandler)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Course Recommender UI is running at: {url}")
    print("Press Ctrl+C to stop the server.")

    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=[url]).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local web UI prototype for course_recommendation.py"
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="Server port (default: 8501)"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the default browser",
    )
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
