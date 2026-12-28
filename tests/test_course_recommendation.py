import json
import unittest

import pandas as pd

from src.course_recommendation import (
    DEFAULT_COURSES_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    DEFAULT_TOPIC_EMBEDDINGS_PATH,
    DEFAULT_TOPICS_PATH,
    _CORE_COURSE_RE,
    recommend_courses,
)
from src.course_recommendation_ui import _build_metadata, _format_recommendations


class TestCourseRecommendation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.courses_df = pd.read_csv(DEFAULT_COURSES_PATH)
        cls.sample_taken = cls.courses_df["Course Code"].head(10).tolist()

    def test_default_data_files_exist(self) -> None:
        for path in (
            DEFAULT_COURSES_PATH,
            DEFAULT_EMBEDDINGS_PATH,
            DEFAULT_TOPIC_EMBEDDINGS_PATH,
            DEFAULT_TOPICS_PATH,
        ):
            self.assertTrue(path.exists(), f"Missing data file: {path}")

    def test_recommend_from_taken_courses(self) -> None:
        recs = recommend_courses(self.sample_taken, top_n=5)
        self.assertEqual(len(recs), 5)
        self.assertEqual(
            list(recs.columns[:3]), ["Course Code", "Course Name", "Similarity"]
        )
        # Taken courses must be excluded from recommendations
        self.assertTrue(set(recs["Course Code"]).isdisjoint(self.sample_taken))
        # Similarities must be sorted descending
        sims = recs["Similarity"].tolist()
        self.assertEqual(sims, sorted(sims, reverse=True))
        # Not-offered courses must be excluded
        combined = recs.astype(str).agg(" ".join, axis=1)
        self.assertFalse(
            combined.str.contains(
                r"no offering|not offered|kein angebot", case=False, regex=True
            ).any()
        )

    def test_core_courses_only_raises(self) -> None:
        core_only = [
            code for code in self.sample_taken if _CORE_COURSE_RE.search(str(code))
        ]
        self.assertTrue(core_only, "Expected core courses in sample_taken")
        with self.assertRaises(ValueError):
            recommend_courses(core_only, top_n=5)

    def test_recommend_from_topics_by_name_and_id(self) -> None:
        by_name = recommend_courses(
            topics=["Sustainability", "Large language models"], top_n=5
        )
        self.assertEqual(len(by_name), 5)

        by_id = recommend_courses(topics={12}, top_n=5)
        self.assertEqual(len(by_id), 5)

    def test_recommend_combined_courses_and_topics(self) -> None:
        recs = recommend_courses(self.sample_taken, topics={12}, top_n=5)
        self.assertEqual(len(recs), 5)
        self.assertTrue(set(recs["Course Code"]).isdisjoint(self.sample_taken))

    def test_filters(self) -> None:
        spring_recs = recommend_courses(
            self.sample_taken, top_n=5, semester="Spring", ects=6, language="en"
        )
        fss_recs = recommend_courses(
            self.sample_taken, top_n=5, semester="FSS", ects=6, language="en"
        )
        pd.testing.assert_frame_equal(spring_recs, fss_recs)
        self.assertGreater(len(spring_recs), 0)
        self.assertTrue((spring_recs["ECTS"] == 6).all())
        self.assertTrue(
            spring_recs["Semester"].str.contains("Spring", case=False, na=False).all()
        )
        self.assertTrue(
            spring_recs["Language"].str.contains("en", case=False, na=False).all()
        )

        fall_recs = recommend_courses(
            self.sample_taken, top_n=5, semester="HWS"
        )
        self.assertGreater(len(fall_recs), 0)
        self.assertTrue(
            fall_recs["Semester"].str.contains("Fall", case=False, na=False).all()
        )

        exam_recs = recommend_courses(
            self.sample_taken, top_n=5, exam_type="Written exam"
        )
        self.assertGreater(len(exam_recs), 0)
        self.assertTrue(
            exam_recs["Exam"].str.contains("Written exam", case=False, na=False).all()
        )

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            recommend_courses([], top_n=5)
        with self.assertRaises(TypeError):
            recommend_courses("ACC/MAN 560 (ACC/MAN 5600)", top_n=5)  # type: ignore[arg-type]

    def test_ui_helpers_json_serializable(self) -> None:
        metadata = _build_metadata()
        self.assertIn("courses", metadata)
        self.assertIn("topics", metadata)
        self.assertGreater(len(metadata["courses"]), 0)
        self.assertGreater(len(metadata["topics"]), 0)
        json.dumps(metadata, allow_nan=False)

        recs_df = recommend_courses(topics=["Sustainability"], top_n=3)
        formatted = _format_recommendations(recs_df)
        self.assertEqual(len(formatted), 3)
        self.assertEqual(formatted[0]["rank"], 1)
        json.dumps(formatted, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
