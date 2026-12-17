"""Rebuild the selected historical reading list from bibliographic identifiers."""

import json
import time

import requests

from fetchers import ARXIV_API, _parse_arxiv_response
from storage import BASE, key, paths, read_pair, update

ARXIV = [
    "1206.5533",
    "1301.3781",
    "1310.4546",
    "1312.4400",
    "1312.5602",
    "1312.6114",
    "1406.1078",
    "1406.2661",
    "1409.0473",
    "1409.1556",
    "1409.2329",
    "1409.3215",
    "1412.3555",
    "1412.6572",
    "1412.6980",
    "1502.03167",
    "1503.02531",
    "1505.04597",
    "1508.07909",
    "1511.03643",
    "1511.06434",
    "1511.07122",
    "1512.00567",
    "1512.03385",
    "1603.05027",
    "1606.03498",
    "1606.06565",
    "1606.07792",
    "1606.08415",
    "1607.06450",
    "1609.02907",
    "1611.07004",
    "1701.06538",
    "1703.10593",
    "1706.02216",
    "1706.03741",
    "1706.03762",
    "1706.04599",
    "1707.06347",
    "1710.10903",
    "1712.01815",
    "1801.06146",
    "1802.05365",
    "1802.05751",
    "1803.01271",
    "1803.05457",
    "1807.03748",
    "1807.03819",
    "1809.07454",
    "1810.04805",
    "1812.08008",
    "1904.11486",
    "1905.11946",
    "1910.10683",
    "2001.08361",
    "2002.05709",
    "2004.04906",
    "2005.11401",
    "2005.12872",
    "2005.14165",
    "2006.11239",
    "2009.03300",
    "2010.11929",
    "2101.03961",
    "2103.00020",
    "2106.09685",
    "2112.10752",
    "2201.11903",
    "2203.02155",
    "2205.14135",
    "2210.03629",
    "2302.04761",
    "2302.13971",
    "2303.08774",
    "2305.14314",
    "2307.09288",
    "2310.11511",
]
DOIS = [
    "10.1162/neco.1997.9.8.1735",
    "10.1109/5.726791",
    "10.1093/mind/lix.236.433",
    "10.1109/72.279181",
    "10.1162/neco.2006.18.7.1527",
    "10.1126/science.1127647",
    "10.1145/3065386",
]
IDENTIFIERS = set(ARXIV) | {"https://doi.org/" + d for d in DOIS}


def fetch_early(doi):
    res = requests.get(
        "https://api.openalex.org/works/https://doi.org/" + doi, timeout=40
    )
    res.raise_for_status()
    d = res.json()
    words = sorted(
        (n, w) for w, ps in (d.get("abstract_inverted_index") or {}).items() for n in ps
    )
    if not words:
        raise ValueError("Missing abstract for " + doi)
    return {
        "type": "research",
        "source": "OpenAlex",
        "title": d["title"],
        "authors": ", ".join(a["author"]["display_name"] for a in d["authorships"][:4]),
        "text": d["title"] + ". " + " ".join(w for _, w in words),
        "url": d["doi"],
        "timestamp": d["publication_date"],
        "page": "N/A",
        "citations": 0,
        "fields": ["Foundations"],
    }


def seed():
    from encoder import load_encoder

    existing = {key(r) for r in read_pair(*paths())[1] if r.get("type") == "research"}
    cache = BASE / ".catalog"
    cache.mkdir(exist_ok=True)
    papers = {}
    for file in [*cache.glob("classics*.json"), cache / "early.json"]:
        if file.exists():
            for row in json.loads(file.read_text(encoding="utf8")):
                if key(row) in IDENTIFIERS:
                    papers[key(row)] = row
    missing = sorted(set(ARXIV) - existing - papers.keys())
    for i in range(0, len(missing), 40):
        group = missing[i : i + 40]
        time.sleep(3.2)
        res = requests.get(
            ARXIV_API,
            params={"id_list": ",".join(group), "max_results": len(group)},
            timeout=75,
        )
        res.raise_for_status()
        papers.update(
            {key(r): r for r in _parse_arxiv_response(res.content) if key(r) in group}
        )
    for doi in DOIS:
        url = "https://doi.org/" + doi
        if url not in papers and url not in existing:
            papers[url] = fetch_early(doi)
    if IDENTIFIERS - existing - papers.keys():
        raise ValueError("Incomplete historical records")
    for p in papers.values():
        if p["url"].endswith("mind/lix.236.433"):
            # The provider includes a long extract of the text rather than an abstract.
            p["section"] = "Opening excerpt"
            p["text"] = p["text"][:1250].rsplit(". ", 1)[0] + "."
    print(
        "Previously present",
        len(existing & IDENTIFIERS),
        "of",
        len(IDENTIFIERS),
        flush=True,
    )
    print("Added", update(list(papers.values()), load_encoder), flush=True)


if __name__ == "__main__":
    seed()
