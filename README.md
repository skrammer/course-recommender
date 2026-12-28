# MMM Course Recommender

An embedding-based course recommendation engine and zero-dependency local web UI for the **Mannheim Master in Management (MMM)** module catalogue at the University of Mannheim.

It uses precomputed multilingual dense embeddings (`intfloat/multilingual-e5-base`) and BERTopic cluster centroids to recommend elective courses based on completed electives, preferred topics, or a combination of both.

## Features

- **Multilingual semantic matching**: Course recommendations are ranked by cosine similarity using L2-normalized embeddings from `intfloat/multilingual-e5-base`.
- **Topic-based & hybrid recommendations**: Select completed courses, BERTopic topic preferences (by name or ID), or combine both. When both are provided, each group's unit-normalized mean embedding is weighted equally (**50% / 50%**) regardless of how many items are in each group.
- **Smart exclusions**: Mandatory core courses (`CC` / `BE`) are automatically excluded from the preference profile, already-taken courses are excluded from results, and courses marked as currently not offered (`no offering`, `not offered`, `kein angebot`) are filtered out before ranking.
- **Flexible filters**: Filter candidates by semester (`Fall`/`Spring` or `HWS`/`FSS`), ECTS credits, language (`en`, `de`, or bilingual `de, en`), and exam format.
- **Built-in bilingual web UI**: Lightweight local single-page web interface (English / German) served via Python's built-in `ThreadingHTTPServer` — no frontend build step or web framework required.

## Repository Layout

```text
course-recommender/
├── .gitattributes
├── .gitignore
├── AI_USAGE.md
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-pipeline.txt
├── data/
│   ├── MMM_Modulcatalogue.csv              # Scraped MMM module catalogue
│   ├── MMM_Modulcatalogue_embeddings.npz   # Precomputed course embeddings
│   ├── topics.csv                          # BERTopic cluster metadata & labels
│   └── topic_embeddings.npz                # Precomputed topic centroid embeddings
├── notebooks/
│   ├── 01_modulcatalogue_scraper.ipynb     # Scrapes the MMM module catalogue
│   ├── 02_embedding_calculations.ipynb     # Computes course embeddings (E5)
│   ├── 03_topic_modelling.ipynb            # Clusters courses with BERTopic
│   └── experimental/
│       └── keyword_creation.ipynb          # Experimental LLM keyword extraction
├── src/
│   ├── __init__.py
│   ├── course_recommendation.py            # Core recommendation engine
│   └── course_recommendation_ui.py         # Local web UI server & JSON API
└── tests/
    └── test_course_recommendation.py       # Unit & smoke tests (stdlib unittest)
```

## Quickstart

### 1. Clone and set up a virtual environment

```bash
git clone <repository-url>
cd course-recommender
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install the runtime dependencies:

```bash
pip install -r requirements.txt
```

### 2. Launch the web UI

Run as a module from the repository root:

```bash
python -m src.course_recommendation_ui
```

Or run the script directly:

```bash
python src/course_recommendation_ui.py
```

By default, the server starts at `http://127.0.0.1:8501` and opens your default browser.

Available CLI options:

- `--host` — Bind host (default: `127.0.0.1`)
- `--port` — Server port (default: `8501`)
- `--no-browser` — Do not automatically open the browser

## Python API Usage

```python
from src.course_recommendation import recommend_courses

# Recommend courses based on completed electives (CC/BE core courses are ignored in the profile)
recs = recommend_courses(
    courses_taken_codes=[
        "ACC/MAN 560 (ACC/MAN 5600)",
        "ACC/MAN 660 (ACC/MAN 6600)",
    ],
    top_n=5,
    semester="Spring",  # also accepts "FSS" / "HWS" / "Fall"
    ects=6,
    language="en",
)
print(recs[["Course Code", "Course Name", "Similarity"]])

# Recommend courses from topics only (accepts topic names or numeric IDs)
topic_recs = recommend_courses(
    topics=["Sustainability", "Large language models"],
    top_n=5,
)

# Combine completed courses and topics (weighted 50% / 50%)
hybrid_recs = recommend_courses(
    courses_taken_codes=["ACC/MAN 560 (ACC/MAN 5600)"],
    topics={12},
    top_n=5,
)
```

You can also run the built-in CLI example script:

```bash
python src/course_recommendation.py
```

## Reproducing the Data Pipeline

Precomputed data files are already included in `data/`, so you can run the recommender and UI immediately without GPU/ML dependencies. To regenerate the dataset from scratch:

1. Install pipeline dependencies:
   ```bash
   pip install -r requirements-pipeline.txt
   ```
2. Download NLTK stopwords (required by `03_topic_modelling.ipynb`):
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```
3. Run the notebooks in order:
   1. `notebooks/01_modulcatalogue_scraper.ipynb` → writes `data/MMM_Modulcatalogue.csv`
   2. `notebooks/02_embedding_calculations.ipynb` → writes `data/MMM_Modulcatalogue_embeddings.npz`
   3. `notebooks/03_topic_modelling.ipynb` → writes `data/topics.csv` and `data/topic_embeddings.npz`

All notebooks automatically resolve `data/` relative to the repository root, regardless of whether Jupyter is started from the repo root, `notebooks/`, or `notebooks/experimental/`.

### Experimental Notebook

`notebooks/experimental/keyword_creation.ipynb` is a prototype exploring local LLM keyword extraction (`Qwen/Qwen2.5-3B-Instruct`). Its generated cache and output files (`data/cache.json`, `data/cache_fixed.json`, `data/MMM_Modulcatalogue_keywords.csv`) are git-ignored.

## Running Tests

Tests use Python's standard library `unittest` (no extra packages needed):

```bash
python -m unittest discover -s tests -v
```

## AI Usage

Generative AI coding assistants were used selectively during development for UI prototyping, code refactoring and comments, repository setup, documentation, and smoke tests. See [AI_USAGE.md](AI_USAGE.md) for a detailed breakdown (including the distinction between development tools and offline ML/LLM models used in the notebooks).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
