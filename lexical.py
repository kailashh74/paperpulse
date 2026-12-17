"""Compact inverted postings with the rank-bm25 Okapi scoring convention."""

from array import array
from collections import Counter
from math import log

import numpy as np


class InvertedBM25:
    def __init__(self, corpus):
        self.postings = {}
        lengths = []
        for doc_id, words in enumerate(corpus):
            lengths.append(len(words))
            for token, count in Counter(words).items():
                if token not in self.postings:
                    self.postings[token] = array("I")
                self.postings[token].extend((doc_id, count))
        self.size = len(lengths)
        average = sum(lengths) / max(1, self.size)
        self.norm = 1.5 * (0.25 + 0.75 * np.asarray(lengths) / (average or 1))
        self.idf = {}
        for word, pairs in self.postings.items():
            freq = len(pairs) // 2
            self.idf[word] = log(self.size - freq + 0.5) - log(freq + 0.5)
        floor = 0.25 * sum(self.idf.values()) / max(len(self.idf), 1)
        for word, value in self.idf.items():
            if value < 0:
                self.idf[word] = floor

    def get_scores(self, query):
        scores = np.zeros(self.size)
        for word in query:
            if word in self.postings:
                pairs = np.frombuffer(self.postings[word], dtype=np.uint32)
                ids, count = pairs[::2], pairs[1::2]
                scores[ids] += self.idf[word] * (count * 2.5 / (count + self.norm[ids]))
        return scores
