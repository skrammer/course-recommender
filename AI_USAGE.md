# AI Usage Disclosure

## Overview

This document transparently summarizes where generative AI was used in the **MMM Course Recommender** project.

The project concept, data pipeline, and core recommendation design were driven by the author. Generative AI coding assistants were used selectively as a productivity aid for UI prototyping, code refactoring and documentation, repository setup, and smoke testing.

## Development-Time Generative AI Assistance

| Area | Scope of Assistance |
| --- | --- |
| **Web UI Prototype** (`src/course_recommendation_ui.py`) | Prototyping and building the zero-dependency local bilingual (EN/DE) web interface (HTML/CSS/JS frontend and Python `ThreadingHTTPServer` JSON API wrapper). |
| **Code Refactoring & Comments** | Code cleanup, docstrings, and inline comments across Python modules and Jupyter notebooks. |
| **Repository Setup, Portability & Documentation** | Organizing the repository layout, replacing machine-specific paths with portable `pathlib`-based paths, and drafting configuration and documentation files (`README.md`, `requirements.txt`, `requirements-pipeline.txt`, `pyproject.toml`, `.gitignore`, `.gitattributes`, and this file). |
| **Smoke & Unit Tests** (`tests/test_course_recommendation.py`) | Writing `unittest`-based verification tests covering recommendation logic, filtering, input validation, and JSON serialization of UI helper outputs. |

## Author-Driven Core Work

The following core aspects were authored and directed by the repository owner:

- Problem definition and overall project scope
- MMM module catalogue scraping (`notebooks/01_modulcatalogue_scraper.ipynb`)
- Dense embedding generation pipeline (`notebooks/02_embedding_calculations.ipynb`)
- BERTopic clustering, custom bilingual stopword curation, cluster merging, and manual topic labeling (`notebooks/03_topic_modelling.ipynb`)
- Experimental keyword-extraction notebook setup (`notebooks/experimental/keyword_creation.ipynb`)
- Core recommendation logic design (elective and topic preference weighting, exclusion of mandatory `CC`/`BE` core courses from preference profiles, filtering out unavailable courses, and catalogue filtering criteria)
- Review, testing, and validation of all AI-assisted changes

## In-Project ML & LLM Models (Distinct from Development Tools)

- **Runtime recommender & web UI**: Neither `src/course_recommendation.py` nor `src/course_recommendation_ui.py` calls any external generative AI API. Recommendations run locally and deterministically using precomputed NumPy embeddings and pandas.
- **Offline data pipeline notebooks**:
  - `intfloat/multilingual-e5-base` for dense multilingual course embeddings (`02_embedding_calculations.ipynb`)
  - BERTopic with UMAP and HDBSCAN for topic clustering (`03_topic_modelling.ipynb`)
  - `Qwen/Qwen2.5-3B-Instruct` (local open-weights LLM) used **only** in the experimental prototype `notebooks/experimental/keyword_creation.ipynb`

## Review & Accountability

All AI-assisted code, configuration, and documentation were reviewed and verified through unit tests and live local server checks. The author takes full responsibility for the contents and quality of this repository.
