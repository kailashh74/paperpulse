import hashlib
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

import api
from ingest import chunk_text, extract_text_from_pdf
from retriever import Retriever
from storage import paths, read_pair, update


class FixtureEncoder:
    max_seq_length = 96

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

        def num_special_tokens_to_add(self, pair=False):
            return 2

    tokenizer = Tokenizer()

    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), 384), dtype="float32")
        for i, text in enumerate(texts):
            for term in re.findall(r"\w+", text.lower()):
                vectors[
                    i, int(hashlib.sha256(term.encode()).hexdigest()[:6], 16) % 384
                ] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)


class WorkspaceTests(unittest.TestCase):
    def test_learning_report_uses_a_bound_snapshot(self):
        r = self.http.post(
            "/api/search", json={"query": "retrieval evaluation", "mode": "learn"}
        ).json()
        src = r["sources"][0]
        notes = {
            "mechanism": {"text": src["evidence"][0]["quote"], "citations": ["1.1"]}
        }
        with (
            patch("analysis_notes.local_model", return_value=True),
            patch("analysis_notes.complete", return_value=notes) as generate,
        ):
            path = "/api/analysis/" + r["analysis_id"]
            for _ in range(2):
                self.assertEqual(
                    self.http.post(path).json()["notes"][0]["refs"], [[0, 0]]
                )
            generate.assert_called_once()
        self.assertEqual(self.http.post("/api/analysis/expired").status_code, 404)

    def test_specific_paper_exploration_respects_filters(self):
        from research import source_id

        q = {
            "mode": "gaps",
            "paper_id": source_id(self.paper),
            "query": self.paper["title"],
        }
        report = self.http.post("/api/search", json=q).json()
        self.assertEqual(len(report["sources"]), 1)
        self.assertIn("limited to English", report["signals"][0]["text"])
        for extra in (
            {"source": "pdf"},
            {"start": "2026-12-20"},
            {"paper_id": "a" * 20},
        ):
            self.assertEqual(
                self.http.post("/api/search", json=q | extra).json()["sources"], []
            )

    def test_later_methods_and_unlinked_numbers_are_rejected(self):
        from analysis_notes import checked

        excerpts = {
            "1.1": "An attention mechanism learns to align words during neural machine translation."
        }
        report = {"mode": "learn"}
        for claim, citation in [
            ("The Transformer learns to align words in translation.", "1.1"),
            ("Attention improves machine translation by 25 percent.", "1.1"),
            ("Attention helps align words during translation.", "3.3"),
        ]:
            self.assertEqual(
                checked(
                    report,
                    {"example": {"text": claim, "citations": [citation]}},
                    excerpts,
                ),
                [],
            )

    def test_study_path_never_bypasses_year_filters(self):
        from study import reading_path

        row = self.paper | {"arxiv_id": "1706.03762", "timestamp": "2017-06-12"}
        report = {"objective": "What is a transformer?", "sources": []}
        reading_path(report, [row], [], 5)
        self.assertEqual(report["sources"], [])
        reading_path(report, [row], None, 5)
        self.assertTrue(report["sources"][0]["classic"])
        self.assertEqual(report["lesson"]["refs"], [[0, 0]])

    def test_trends_use_share_and_link_only_current_papers(self):
        from study import recent_topics

        def week(day, n, total):
            return [
                self.paper
                | {
                    "timestamp": day,
                    "text": "Reinforcement learning is used for control."
                    if i < n
                    else "Other topic.",
                    "arxiv_id": day + str(i),
                }
                for i in range(total)
            ]

        old = week("2026-12-04", 8, 20)
        new = week("2026-12-11", 6, 10)
        trend = recent_topics(old + new)["topics"][0]
        self.assertEqual(trend["change"], 200)
        self.assertTrue(all(p["date"] == "2026-12-11" for p in trend["papers"]))
        self.assertFalse(recent_topics(old + week("2026-12-11", 10, 40))["topics"])

    def test_survey_prefers_studies_covering_the_whole_question(self):
        from research import review

        def paper(pid, topic, similarity):
            return {
                "title": topic,
                "arxiv_id": pid,
                "type": "research",
                "text": topic
                + ". Results show that "
                + topic.lower()
                + " changes benchmark accuracy.",
                "sem_score": similarity,
            }

        one = paper("1", "Hallucinations in language models", 0.9)
        both = paper("2", "Retrieval and hallucinations in language models", 0.7)
        result = review(
            lambda _: [one, both],
            "How does retrieval reduce hallucinations in language models?",
            1,
            focused=True,
        )
        self.assertEqual(result["sources"][0]["title"], both["title"])

    def test_comparison_checks_each_source_separately(self):
        from survey import synthesize

        first = "Longer context windows reduce retrieval latency by 10 percent."
        second = "Shorter context windows reduce retrieval costs by 30 percent."
        report = {
            "objective": "retrieval",
            "sources": [
                {"evidence": [{"quote": x, "facet": "Results"}]}
                for x in (first, second)
            ],
        }
        pair = (
            "The first study reports that "
            + first[:-1]
            + ", while the second reports that "
            + second
        )
        with patch("survey.generate", return_value=[first, second, pair]):
            self.assertEqual(
                synthesize(report)["comparisons"][0]["refs"], [[0, 0], [1, 0]]
            )
        with patch(
            "survey.generate", return_value=[first, second, pair.replace("30", "10")]
        ):
            self.assertFalse(synthesize(report)["comparisons"])

    def test_survey_preserves_uncertainty_and_measurements(self):
        from survey import supported

        finding = "The retrieval method may reduce latency from 60 to 40 seconds."
        source = ["We find that " + finding.lower()]
        self.assertTrue(supported(finding, source))
        for replacement in (
            finding.replace("may ", ""),
            finding.replace("reduce", "increase"),
            finding.replace("60 to 40", "40 to 60"),
            finding.replace("may", "may not"),
        ):
            self.assertFalse(supported(replacement, source))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.encoder = FixtureEncoder()
        for module in ("retriever", "ingest"):
            p = patch(module + ".load_encoder", return_value=self.encoder)
            p.start()
            self.addCleanup(p.stop)
        self.paper = {
            "type": "research",
            "title": "Retrieval evaluation",
            "arxiv_id": "1234.56789",
            "url": "https://arxiv.org/abs/1234.56789",
            "timestamp": "2026-12-05",
            "text": "Retrieval evaluation. Our retrieval method compares two evidence models. Results show improved accuracy on the benchmark. However, evidence is limited to English.",
        }
        update([self.paper], lambda: self.encoder, self.root)
        self.data = Retriever(*paths(self.root))
        mock = patch("api.library", return_value=self.data)
        mock.start()
        self.addCleanup(mock.stop)
        self.http = TestClient(api.app)
        self.addCleanup(self.http.close)

    def test_report_verification(self):
        response = self.http.post(
            "/api/search", json={"query": "retrieval evaluation", "mode": "review"}
        )
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual(len(report["plan"]), 3)
        src = report["sources"][0]
        self.assertEqual(report["questions"][0]["source"], src["id"])
        e = src["evidence"][0]
        citation = {k: e[k] for k in ("quote", "offset", "page", "passage_sha256")}
        citation["source"] = src["id"]
        self.assertTrue(self.http.post("/api/verify", json=citation).json()["verified"])
        citation["quote"] = "Invented numerical result."
        self.assertFalse(
            self.http.post("/api/verify", json=citation).json()["verified"]
        )

    def test_survey_rejects_invented_number_and_skips_empty_evidence(self):
        with patch(
            "survey.generate",
            return_value=["Results show improved accuracy of 99% on the benchmark."],
        ) as model:
            response = self.http.post(
                "/api/search", json={"query": "retrieval evaluation", "mode": "survey"}
            ).json()
            item = response["survey"]["insights"][0]
            self.assertEqual(item["kind"], "Excerpt")
            source, passage = item["refs"][0]
            self.assertEqual(
                item["text"], response["sources"][source]["evidence"][passage]["quote"]
            )
            empty = self.http.post(
                "/api/search", json={"query": "croissant", "mode": "survey"}
            ).json()
            self.assertFalse(empty["survey"]["insights"])
            model.assert_called_once()

    def test_validation_and_filtering(self):
        self.assertEqual(self.http.get("/api/library").json()["papers"], 1)
        for q in (
            {"query": "  "},
            {"query": "x", "limit": 0},
            {"query": "x", "start": "2026-12-31", "end": "2026-01-01"},
        ):
            self.assertEqual(self.http.post("/api/search", json=q).status_code, 422)
        for filters in ({"start": "2026-12-10"}, {"source": "pdf"}):
            self.assertEqual(
                self.http.post(
                    "/api/search", json={"query": "retrieval", **filters}
                ).json()["sources"],
                [],
            )
        self.assertEqual(
            self.http.post(
                "/api/search", json={"query": "croissant", "mode": "review"}
            ).json()["sources"],
            [],
        )
        self.assertEqual(self.http.get("/api/pdfs/" + "0" * 64).status_code, 404)

    def test_pdf_sections_replacement_and_serving(self):
        root = self.root / "docs"
        root.mkdir()
        pdf = root / "fixture.pdf"

        def write_pdf(result):
            with pymupdf.open() as doc:
                doc.new_page().insert_text(
                    (55, 70),
                    "Methods\nThe retrieval method compares two evidence models.",
                )
                doc.new_page().insert_text((55, 70), "Results\n" + result)
                doc.save(pdf)
            chunks = [c for p in extract_text_from_pdf(pdf) for c in chunk_text(p)]
            update(chunks, lambda: self.encoder, self.root, replace_pdfs=True)
            return chunks

        old = write_pdf("The first benchmark result was measured yesterday.")
        self.assertEqual(
            [(c["page"], c["section"]) for c in old], [(1, "Methods"), (2, "Results")]
        )
        new = write_pdf("The revised benchmark result was measured today.")
        rows = read_pair(*paths(self.root))[1]
        self.assertEqual(len(rows), 3)
        self.assertNotIn(old[1]["text"], [r["text"] for r in rows])
        with (
            patch("api.library", return_value=Retriever(*paths(self.root))),
            patch("api.ROOT", self.root),
        ):
            url = "/api/pdfs/" + new[0]["file_sha256"]
            self.assertEqual(self.http.get(url).content, pdf.read_bytes())
            self.assertEqual(
                self.http.get("/api/pdfs/" + old[0]["file_sha256"]).status_code, 404
            )
            res = self.http.post(
                "/api/search", json={"query": "retrieval", "source": "pdf"}
            ).json()
            self.assertEqual(len(res["sources"]), 1)
            self.assertTrue(res["sources"][0]["url"].startswith(url + "#page="))


if __name__ == "__main__":
    unittest.main()
