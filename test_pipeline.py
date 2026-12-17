"""Regression tests for storage and search with no provider calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from lexical import InvertedBM25
from routing import search_sources
from storage import distinct_records, paths, read_pair, update


class PipelineTests(unittest.TestCase):
    def test_backfill_uses_only_query_checkpoints(self):
        import catalog

        digest = "b" * 64
        for filename in (
            "early.json",
            "classics0.json",
            digest + ".json",
            digest + ".vectors",
        ):
            (self.root / filename).touch()
        with patch.object(catalog, "CACHE", self.root):
            self.assertEqual(
                list(catalog.cached_pages("json")), [self.root / (digest + ".json")]
            )

    def test_paginated_refresh_skips_existing_ids_and_late_duplicates(self):
        from datetime import date

        import catalog

        pages = [
            ([{"arxiv_id": "2401.12345v2"}, {"arxiv_id": "2401.55555"}], 2, 4),
            ([{"arxiv_id": "2401.55555v2"}, {"arxiv_id": "2401.67890"}], 2, 4),
        ]
        with (
            patch.object(catalog, "CACHE", self.root),
            patch.object(catalog, "fetch_page", side_effect=pages) as fetch,
        ):
            rows = catalog.collect({"2401.12345"}, None, since=date.today())
        self.assertEqual(len(rows), 2)
        self.assertEqual([call.args[3] for call in fetch.call_args_list], [0, 2])

    def test_refresh_failure_keeps_watermark(self):
        from live_ingest import run_update

        marker = self.root / ".last_refresh"
        with (
            patch("live_ingest.BASE", self.root),
            patch("live_ingest.LAST_REFRESH", marker),
            patch("live_ingest.paths", return_value=paths(self.root)),
            patch("live_ingest.collect", side_effect=RuntimeError("partial response")),
            self.assertRaises(RuntimeError),
        ):
            run_update()
        self.assertFalse(marker.exists())

    def test_daily_refresh_retries_from_last_success_and_runs_once(self):
        import os
        from datetime import date, timedelta

        from live_ingest import run_update

        marker = self.root / ".last_refresh"
        marker.touch()
        previous = marker.stat().st_mtime - 4 * 86400
        os.utime(marker, (previous, previous))
        with (
            patch("live_ingest.BASE", self.root),
            patch("live_ingest.LAST_REFRESH", marker),
            patch("live_ingest.paths", return_value=paths(self.root)),
            patch("live_ingest.collect", return_value=[]) as collect,
            patch("live_ingest.update", return_value=0) as publish,
        ):
            run_update(scheduled=True)
            run_update(scheduled=True)
        collect.assert_called_once()
        self.assertEqual(
            collect.call_args.kwargs["since"],
            date.fromtimestamp(previous) - timedelta(days=7),
        )
        publish.assert_called_once()

    def test_inverted_scores_match_reference(self):
        corpus = [["common", "one", "one"], ["common", "two"], ["common", "three"], []]
        query = ["common", "two", "unknown", "one", "one"]
        np.testing.assert_allclose(
            InvertedBM25(iter(corpus)).get_scores(query),
            BM25Okapi(corpus).get_scores(query),
            atol=1e-12,
        )

    def test_legacy_duplicates_preserve_vector_alignment(self):
        rows = [
            {"url": "https://arxiv.org/abs/2401.12345v1", "text": "first version"},
            {"arxiv_id": "2401.67890", "text": "different paper"},
            {"arxiv_id": "2401.12345v2", "text": "updated version"},
        ]
        original = faiss.IndexFlatIP(3)
        original.add(np.eye(3, dtype="float32"))
        distinct, kept = distinct_records(original, rows)
        self.assertEqual(kept, [rows[2], rows[1]])
        self.assertEqual(original.ntotal, 3)
        np.testing.assert_array_equal(distinct.reconstruct(0), original.reconstruct(2))
        np.testing.assert_array_equal(distinct.reconstruct(1), original.reconstruct(1))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.doc = {"text": "a paper", "arxiv_id": "2401.12345"}
        self.encoder = Mock()
        self.encoder.return_value.encode.return_value = np.eye(1, 384, dtype="float32")
        update([self.doc], self.encoder, self.root)

    def test_duplicate_and_retry(self):
        before = paths(self.root)
        duplicate = {"text": "same paper", "url": "https://arxiv.org/abs/2401.12345v2"}
        self.assertEqual(update([duplicate], self.encoder, self.root), 0)
        self.assertEqual(paths(self.root), before)
        second = {"text": "second", "arxiv_id": "2401.67890"}
        self.encoder.return_value.encode.return_value = np.eye(
            1, 384, k=1, dtype="float32"
        )
        self.assertEqual(update([second, second], self.encoder, self.root), 1)
        index, rows = read_pair(*paths(self.root))
        self.assertEqual(rows, [self.doc, second])
        self.assertEqual(index.ntotal, 2)
        self.assertEqual(index.reconstruct(1)[1], 1)

    def test_daily_rotation_preserves_original_and_previous_library(self):
        original = paths(self.root)
        daily = []
        for n in range(3):
            update([{"text": f"paper {n}"}], self.encoder, self.root, daily=True)
            daily.append(paths(self.root))
        self.assertTrue(all(p.exists() for p in original + daily[1] + daily[2]))
        self.assertTrue(all(not p.exists() for p in daily[0]))
        self.assertEqual(len(read_pair(*paths(self.root))[1]), 4)

    def test_failed_publish(self):
        before = paths(self.root)
        with (
            patch("storage.os.replace", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            update([{"text": "new"}], self.encoder, self.root)
        self.assertEqual(before, paths(self.root))
        self.assertEqual(read_pair(*before)[1], [self.doc])
        self.assertEqual(len(list(self.root.glob("generation_*"))), 2)

    def test_bad_embeddings(self):
        self.encoder.return_value.encode.return_value = np.zeros((2, 384))
        with self.assertRaises(ValueError):
            update([{"text": "new"}], self.encoder, self.root)
        self.assertEqual(read_pair(*paths(self.root))[1], [self.doc])

    def test_mismatched_pair(self):
        ip, mp = paths(self.root)
        mp.write_text("[]")
        with self.assertRaises(ValueError):
            read_pair(ip, mp)

    @patch("routing.fetch_semantic_scholar", return_value=[])
    def test_empty_search(self, fallback):
        search = Mock()
        search.retrieve.return_value = []
        self.assertEqual(search_sources(search, " ", 5, []), ([], "none", None))
        fallback.assert_not_called()
        self.assertEqual(
            search_sources(search, "unavailable", 5, []), ([], "none", None)
        )
        fallback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
