from __future__ import annotations

"""Embedding-based course recommendation engine for the MMM module catalogue.

Computes cosine similarities between a user's preference vector and all available
candidate courses. Mandatory core courses (CC / BE) are excluded from the user's
elective profile, courses marked as currently not offered are excluded before
filtering and ranking, and when both taken electives and preferred topics are
provided their unit-normalized mean embeddings are weighted equally (0.5 / 0.5).
"""

import ast
import re
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve data paths relative to the repository root so the project works after cloning
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_COURSES_PATH = DATA_DIR / "MMM_Modulcatalogue.csv"
DEFAULT_EMBEDDINGS_PATH = DATA_DIR / "MMM_Modulcatalogue_embeddings.npz"
DEFAULT_TOPIC_EMBEDDINGS_PATH = DATA_DIR / "topic_embeddings.npz"
DEFAULT_TOPICS_PATH = DATA_DIR / "topics.csv"

# Regex matching mandatory core courses (CC / BE) that do not reflect elective preferences
CORE_COURSE_PATTERN = r"\b(?:CC|BE)\s\d{3}\b"
_CORE_COURSE_RE = re.compile(CORE_COURSE_PATTERN)

# Regex matching remarks indicating that a course is currently not offered
NOT_OFFERED_PATTERN = r"no offering|not offered|kein angebot"

# Map German Mannheim semester abbreviations (HWS / FSS) and CSV values to canonical names
SEMESTER_ALIASES = {
    "hws": "fall",
    "fss": "spring",
    "fall": "fall",
    "spring": "spring",
}


def _parse_semester_cell(value: object) -> set[str]:
    """Parse a ``Semester`` CSV cell (e.g. ``\"['Spring', 'Fall']\"``) into normalized names."""
    if pd.isna(value):
        return set()

    text = str(value).strip()
    if not text:
        return set()

    items: list[object]
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            items = list(parsed) if isinstance(parsed, (list, tuple, set)) else [text]
        except (ValueError, SyntaxError):
            items = [text]
    else:
        items = [text]

    normalized: set[str] = set()
    for item in items:
        key = str(item).strip().lower()
        if key:
            normalized.add(SEMESTER_ALIASES.get(key, key))
    return normalized


def _normalize_semester_filter(semester: str | Sequence[str]) -> set[str]:
    """Normalize a single semester string or sequence of strings via ``SEMESTER_ALIASES``."""
    raw_items: list[object]
    if isinstance(semester, str):
        text = semester.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                raw_items = list(parsed) if isinstance(parsed, (list, tuple, set)) else [text]
            except (ValueError, SyntaxError):
                raw_items = [text]
        else:
            raw_items = [text]
    else:
        raw_items = list(semester)

    normalized: set[str] = set()
    for item in raw_items:
        key = str(item).strip().lower()
        if key:
            normalized.add(SEMESTER_ALIASES.get(key, key))
    return normalized


def _parse_language_cell(value: object) -> set[str]:
    """Split a ``Language`` CSV cell (e.g. ``'de, en'``) into lowercase language tokens."""
    if pd.isna(value):
        return set()
    return {part.strip().lower() for part in str(value).split(",") if part.strip()}


def _is_not_offered_mask(courses_df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask for courses containing a not-offered remark in any column."""
    if courses_df.empty:
        return pd.Series(False, index=courses_df.index, dtype=bool)
    return courses_df.apply(
        lambda col: col.astype(str).str.contains(
            NOT_OFFERED_PATTERN, case=False, na=False, regex=True
        )
    ).any(axis=1)


def _load_topic_embeddings(
    topic_embeddings_path: Path | str,
) -> dict[int, np.ndarray]:
    """Load precomputed topic embeddings mapped by integer ``topic_id``."""
    with np.load(topic_embeddings_path) as data:
        topic_embeddings = data["embeddings"]
        topic_ids = data["topic_ids"]
    return {
        int(tid): emb for tid, emb in zip(topic_ids, topic_embeddings)
    }


def _load_topic_name_to_id(topics_path: Path | str) -> dict[str, int]:
    """Load a case-insensitive ``topic_name -> topic_id`` mapping from ``topics.csv``."""
    path = Path(topics_path)
    if not path.exists():
        return {}
    topics_df = pd.read_csv(path)
    if "topic_id" not in topics_df.columns or "topic_names" not in topics_df.columns:
        return {}
    return {
        str(name).strip().lower(): int(tid)
        for tid, name in zip(topics_df["topic_id"], topics_df["topic_names"])
        if pd.notna(name) and pd.notna(tid)
    }


def _resolve_topic_embeddings(
    topics: int | str | Iterable[int | str] | None,
    topic_embeddings_path: Path | str,
    topics_path: Path | str,
) -> list[np.ndarray]:
    """Resolve requested topic IDs or topic names into unique topic embedding vectors."""
    if topics is None:
        return []
    if isinstance(topics, bool):
        raise TypeError("'topics' cannot be a bool.")

    if isinstance(topics, (str, int, np.integer)):
        raw_items: list[object] = [topics]
    else:
        raw_items = list(topics)

    if not raw_items:
        return []

    topic_id_to_emb = _load_topic_embeddings(topic_embeddings_path)
    name_to_id: dict[str, int] | None = None

    resolved_ids: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise TypeError("Topic identifiers cannot be bool values.")

        tid: int | None = None
        if isinstance(item, (int, np.integer)):
            tid = int(item)
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            if name_to_id is None:
                name_to_id = _load_topic_name_to_id(topics_path)
            if text.lower() in name_to_id:
                tid = name_to_id[text.lower()]
            else:
                try:
                    tid = int(text)
                except ValueError:
                    tid = None

        if tid is not None and tid in topic_id_to_emb:
            resolved_ids.append(tid)

    unique_ids = list(dict.fromkeys(resolved_ids))
    return [topic_id_to_emb[tid] for tid in unique_ids]


def _normalized_mean_embedding(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Compute the L2-normalized mean of L2-normalized embedding vectors."""
    matrix = np.asarray(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    normalized = matrix / safe_norms

    mean_vector = np.mean(normalized, axis=0)
    mean_norm = np.linalg.norm(mean_vector)
    if mean_norm == 0:
        raise ValueError(
            "Mean embedding vector has zero norm; cannot compute cosine similarity."
        )
    return mean_vector / mean_norm


def _apply_filters(
    courses_df: pd.DataFrame,
    semester: str | Sequence[str] | None = None,
    ects: int | float | Sequence[int | float] | None = None,
    language: str | Sequence[str] | None = None,
    exam_type: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Apply optional pre-similarity filters to candidate courses."""
    filtered = courses_df

    # Filter by offered semester (accepts CSV values 'Fall'/'Spring' or 'HWS'/'FSS')
    if semester is not None:
        requested_semesters = _normalize_semester_filter(semester)
        if requested_semesters:
            mask = filtered["Semester"].apply(
                lambda val: bool(_parse_semester_cell(val) & requested_semesters)
            )
            filtered = filtered[mask]
        else:
            return filtered.iloc[0:0]

    # Filter by ECTS credits (single number or sequence of numbers)
    if ects is not None:
        if isinstance(ects, bool):
            raise TypeError("'ects' cannot be a bool.")
        if isinstance(ects, (int, float)):
            ects_values = [float(ects)]
        else:
            raw_ects = list(ects)
            if any(isinstance(val, bool) for val in raw_ects):
                raise TypeError("ECTS filter values cannot be bool.")
            ects_values = [float(val) for val in raw_ects]
        filtered = filtered[filtered["ECTS"].isin(ects_values)]

    # Filter by course language (matches single tokens like 'en'/'de' also inside 'de, en')
    if language is not None:
        if isinstance(language, str):
            requested_options = [_parse_language_cell(language)]
        else:
            requested_options = [_parse_language_cell(opt) for opt in language]
        requested_options = [opt for opt in requested_options if opt]
        if requested_options:
            mask = filtered["Language"].apply(
                lambda val: any(
                    req.issubset(_parse_language_cell(val)) for req in requested_options
                )
            )
            filtered = filtered[mask]
        else:
            return filtered.iloc[0:0]

    # Filter by exam type using literal case-insensitive substring matching
    # (regex=False ensures parentheses/symbols in CSV Exam strings work safely)
    if exam_type is not None:
        raw_terms = [exam_type] if isinstance(exam_type, str) else list(exam_type)
        terms = [str(term).strip() for term in raw_terms if str(term).strip()]
        if terms:
            mask = pd.Series(False, index=filtered.index)
            for term in terms:
                mask |= filtered["Exam"].str.contains(
                    term, case=False, na=False, regex=False
                )
            filtered = filtered[mask]
        else:
            return filtered.iloc[0:0]

    return filtered


def recommend_courses(
    courses_taken_codes: Collection[str] | None = None,
    top_n: int = 5,
    semester: str | Sequence[str] | None = None,
    ects: int | float | Sequence[int | float] | None = None,
    language: str | Sequence[str] | None = None,
    exam_type: str | Sequence[str] | None = None,
    topics: int | str | Iterable[int | str] | None = None,
    courses_path: Path | str = DEFAULT_COURSES_PATH,
    embeddings_path: Path | str = DEFAULT_EMBEDDINGS_PATH,
    topic_embeddings_path: Path | str = DEFAULT_TOPIC_EMBEDDINGS_PATH,
    topics_path: Path | str = DEFAULT_TOPICS_PATH,
) -> pd.DataFrame:
    """Recommend courses most similar to the electives already taken and/or preferred topics.

    Courses marked as currently not offered (``"no offering"``, ``"not offered"``,
    or ``"kein angebot"``) are automatically excluded from candidate
    recommendations before computing similarities.

    Parameters
    ----------
    courses_taken_codes : Collection[str] | None, default None
        Optional collection (e.g. list or set) of completed course codes (e.g.
        ``["ACC/MAN 560 (ACC/MAN 5600)"]``). May be omitted or empty if at least
        one valid topic is supplied via ``topics``.
    top_n : int, default 5
        Maximum number of highest-similarity courses to return.
    semester : str | Sequence[str] | None, default None
        Optional filter for semester offered. Accepts CSV values (``"Fall"``, ``"Spring"``,
        ``"['Spring', 'Fall']"``) as well as Mannheim abbreviations (``"HWS"``, ``"FSS"``),
        case-insensitively. Courses offered in both semesters match either semester filter.
    ects : int | float | Sequence[int | float] | None, default None
        Optional filter for ECTS credits (e.g. ``6``, ``4.0``, or ``[4, 6]``).
    language : str | Sequence[str] | None, default None
        Optional filter for language matching ``Language`` column values (e.g. ``"en"``,
        ``"de"``, ``"DE"``, ``"EN"``, ``"de, en"``). A single language matches bilingual
        ``"de, en"`` courses as well; ``"de, en"`` requires both.
    exam_type : str | Sequence[str] | None, default None
        Optional filter for exam format matching ``Exam`` column values (exact CSV string
        or substring, case-insensitive, literal match).
    topics : int | str | Iterable[int | str] | None, default None
        Optional preferred topic IDs (matching ``topic_ids`` in ``topic_embeddings.npz``)
        or topic names (matching ``topic_names`` in ``topics.csv``, case-insensitively),
        passed as a single value, list, set, or other iterable. When both taken electives
        and topics are provided, each group's unit-normalized mean embedding is weighted
        equally (``0.5`` / ``0.5``) regardless of the number of electives or topics.
    courses_path : Path | str, default DEFAULT_COURSES_PATH
        Path to the full course catalogue CSV file.
    embeddings_path : Path | str, default DEFAULT_EMBEDDINGS_PATH
        Path to the ``.npz`` archive containing ``embeddings`` and ``course_codes``.
    topic_embeddings_path : Path | str, default DEFAULT_TOPIC_EMBEDDINGS_PATH
        Path to the ``.npz`` archive containing ``embeddings`` and ``topic_ids``.
    topics_path : Path | str, default DEFAULT_TOPICS_PATH
        Path to the CSV file mapping ``topic_id`` to ``topic_names``.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the top ``top_n`` recommended courses sorted by
        descending cosine similarity, with ``Course Code``, ``Course Name``,
        and ``Similarity`` listed first followed by all remaining catalogue columns.
    """
    if isinstance(courses_taken_codes, str):
        raise TypeError(
            "'courses_taken_codes' must be a collection of course code strings, not a single str."
        )

    taken_codes = list(courses_taken_codes) if courses_taken_codes is not None else []

    # Load the full course catalogue
    courses = pd.read_csv(courses_path)

    # Load precomputed course embeddings and map each course code to its embedding vector
    with np.load(embeddings_path) as course_embeddings:
        embeddings = course_embeddings["embeddings"]
        course_codes = course_embeddings["course_codes"]

    code_to_emb = dict(zip(course_codes, embeddings))

    # Build column order with key recommendation columns first
    remaining_cols = [
        col for col in courses.columns if col not in ("Course Code", "Course Name")
    ]
    output_cols = ["Course Code", "Course Name", "Similarity", *remaining_cols]

    # Exclude mandatory core courses (CC / BE) and deduplicate while preserving order
    electives_taken_codes = list(
        dict.fromkeys(
            code
            for code in taken_codes
            if not _CORE_COURSE_RE.search(str(code)) and code in code_to_emb
        )
    )

    topic_embedding_vectors = _resolve_topic_embeddings(
        topics,
        topic_embeddings_path=topic_embeddings_path,
        topics_path=topics_path,
    )

    if not electives_taken_codes and not topic_embedding_vectors:
        raise ValueError(
            "No elective courses or valid topics with available embeddings were provided."
        )

    # Select candidate courses that have not been taken yet and have an available embedding
    courses_possible = courses[
        ~courses["Course Code"].isin(taken_codes)
        & courses["Course Code"].isin(code_to_emb)
    ].copy()

    # Exclude courses marked as currently not offered BEFORE filtering and computing similarities
    courses_possible = courses_possible[
        ~_is_not_offered_mask(courses_possible)
    ].copy()

    # Apply optional filters BEFORE computing similarities
    courses_possible = _apply_filters(
        courses_possible,
        semester=semester,
        ects=ects,
        language=language,
        exam_type=exam_type,
    )

    if courses_possible.empty or top_n <= 0:
        return pd.DataFrame(columns=output_cols)

    # Build the L2-normalized user preference vector.
    # When both electives and topics are provided, each group's unit-normalized mean
    # contributes equally (0.5 / 0.5) regardless of how many items are in each group.
    group_means: list[np.ndarray] = []
    if electives_taken_codes:
        elective_vectors = [code_to_emb[code] for code in electives_taken_codes]
        group_means.append(_normalized_mean_embedding(elective_vectors))
    if topic_embedding_vectors:
        group_means.append(_normalized_mean_embedding(topic_embedding_vectors))

    if len(group_means) == 1:
        mean_embedding_user = group_means[0]
    else:
        combined_vector = 0.5 * group_means[0] + 0.5 * group_means[1]
        combined_norm = np.linalg.norm(combined_vector)
        if combined_norm == 0:
            raise ValueError(
                "Mean embedding vector has zero norm; cannot compute cosine similarity."
            )
        mean_embedding_user = combined_vector / combined_norm

    # Extract and L2-normalize candidate course embeddings (guarding against zero norms)
    courses_possible_codes = courses_possible["Course Code"].tolist()
    embeddings_possible = np.array(
        [code_to_emb[code] for code in courses_possible_codes]
    )
    possible_norms = np.linalg.norm(embeddings_possible, axis=1, keepdims=True)
    safe_norms = np.where(possible_norms == 0, 1.0, possible_norms)
    embeddings_possible_norm = embeddings_possible / safe_norms

    # Calculate cosine similarity between each candidate course and the preference vector
    courses_possible["Similarity"] = np.dot(
        embeddings_possible_norm, mean_embedding_user
    )

    # Sort descending by similarity, select top_n courses, and order columns cleanly
    highest_similarities = (
        courses_possible.sort_values("Similarity", ascending=False)
        .head(top_n)
        .reset_index(drop=True)[output_cols]
    )
    return highest_similarities


if __name__ == "__main__":
    # Example usage demonstrating unfiltered, filtered, topic-only, and combined recommendations
    all_courses = pd.read_csv(DEFAULT_COURSES_PATH)
    sample_courses_taken_codes = all_courses["Course Code"].head(10).tolist()

    print("=== Unfiltered top 5 recommendations ===")
    recommendations = recommend_courses(sample_courses_taken_codes, top_n=5)
    for _, row in recommendations.iterrows():
        print(
            f"Course Code: {row['Course Code']}, "
            f"Course Name: {row['Course Name']}, "
            f"Similarity: {row['Similarity']:.6f}"
        )

    print("\n=== Filtered top 5 (semester='Spring', ects=6, language='en') ===")
    filtered_recommendations = recommend_courses(
        sample_courses_taken_codes,
        top_n=5,
        semester="Spring",
        ects=6,
        language="en",
    )
    for _, row in filtered_recommendations.iterrows():
        print(
            f"Course Code: {row['Course Code']}, "
            f"Course Name: {row['Course Name']}, "
            f"Similarity: {row['Similarity']:.6f}"
        )

    print("\n=== Topics only top 5 (topics=['Sustainability', 'Large language models']) ===")
    topic_only_recommendations = recommend_courses(
        topics=["Sustainability", "Large language models"],
        top_n=5,
    )
    for _, row in topic_only_recommendations.iterrows():
        print(
            f"Course Code: {row['Course Code']}, "
            f"Course Name: {row['Course Name']}, "
            f"Similarity: {row['Similarity']:.6f}"
        )

    print("\n=== Courses + topic IDs top 5 (topics={12}) ===")
    combined_recommendations = recommend_courses(
        sample_courses_taken_codes,
        top_n=5,
        topics={12},
    )
    for _, row in combined_recommendations.iterrows():
        print(
            f"Course Code: {row['Course Code']}, "
            f"Course Name: {row['Course Name']}, "
            f"Similarity: {row['Similarity']:.6f}"
        )
