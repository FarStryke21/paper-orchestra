# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import requests
import threading
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from thefuzz import fuzz  # type: ignore
import datetime

from dotenv import load_dotenv  # type: ignore

from utils.claude_utils import cache_path_for, read_cache, write_cache

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY")
print(f"Semantic Scholar API key: {'Set' if S2_API_KEY else 'Not Set'}")


# --- PAPER LOOKUP ---
#
# Every citation must be confirmed by a scholarly index. Semantic Scholar rejects
# most requests without an API key, so OpenAlex and arXiv back it up. All sources
# return records in the Semantic Scholar format.


class LookupFailed(Exception):
    """The index could not be queried, as opposed to having no match."""


_arxiv_lock = threading.Lock()
# Titles no index confirmed. Searches often propose the same paper repeatedly,
# and each repeat would use up more of the daily lookup allowance.
_unconfirmed = set()


def _get(url: str, params: Dict, headers: Optional[Dict] = None, attempts: int = 3):
    status = None
    for attempt in range(attempts):
        try:
            rsp = requests.get(url, params=params, headers=headers or {}, timeout=15)
            if rsp.status_code == 200:
                return rsp
            status = rsp.status_code
            if status != 429 and status < 500:
                break
        except requests.RequestException as e:
            status = type(e).__name__
        if attempt + 1 < attempts:
            time.sleep(2 * (attempt + 1))
    raise LookupFailed(f"{url.split('/')[2]} returned {status}")


def _search_s2(title: str) -> List[Dict]:
    rsp = _get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": title,
            "limit": 3,
            "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate",
        },
        headers={"X-API-KEY": S2_API_KEY} if S2_API_KEY else {},
        attempts=3 if S2_API_KEY else 1,
    )
    return rsp.json().get("data") or []


def _search_openalex(title: str) -> List[Dict]:
    words = re.sub(r"[^\w\s]", " ", title)
    rsp = _get(
        "https://api.openalex.org/works",
        params={"filter": f"title.search:{words}", "per-page": 10},
        # Without a (free) key, OpenAlex allows about 100 lookups a day.
        headers=(
            {"Authorization": f"Bearer {OPENALEX_API_KEY}"} if OPENALEX_API_KEY else {}
        ),
    )
    records = []
    for work in rsp.json().get("results") or []:
        inverted = work.get("abstract_inverted_index") or {}
        positions = sorted((i, w) for w, places in inverted.items() for i in places)
        source = (work.get("primary_location") or {}).get("source") or {}
        is_journal = source.get("type") == "journal"
        biblio = work.get("biblio") or {}
        first, last = biblio.get("first_page"), biblio.get("last_page")
        pages = f"{first}--{last}" if first and last and first != last else first
        name = source.get("display_name") or ""
        if "arxiv" in name.lower():
            name = "arXiv"
        # OpenAlex lists CVPR as "<name>/Proceedings - <name>/Proceedings".
        name = name.split("/Proceedings")[0]
        if name.islower():
            name = name.title()
        records.append(
            {
                "title": work.get("title"),
                "authors": [
                    {"name": a["author"]["display_name"]}
                    for a in work.get("authorships") or []
                    if (a.get("author") or {}).get("display_name")
                ],
                "venue": name,
                "year": work.get("publication_year"),
                "abstract": " ".join(w for _, w in positions),
                "citationCount": work.get("cited_by_count"),
                "journal": (
                    {"name": name, "volume": biblio.get("volume"), "pages": pages}
                    if is_journal
                    else None
                ),
                "publicationDate": work.get("publication_date"),
            }
        )
    return records


def _search_arxiv(title: str) -> List[Dict]:
    words = " ".join(re.sub(r"[^\w\s]", " ", title).split())
    # arXiv asks clients to leave three seconds between requests.
    with _arxiv_lock:
        time.sleep(3)
        rsp = _get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f'ti:"{words}"', "max_results": 5},
        )
    atom = "{http://www.w3.org/2005/Atom}"
    records = []
    for entry in ET.fromstring(rsp.content).iter(f"{atom}entry"):
        published = (entry.findtext(f"{atom}published") or "")[:10]
        records.append(
            {
                "title": " ".join((entry.findtext(f"{atom}title") or "").split()),
                "authors": [
                    {"name": a.findtext(f"{atom}name")}
                    for a in entry.iter(f"{atom}author")
                ],
                "venue": "arXiv",
                "year": int(published[:4]) if published else None,
                "abstract": " ".join((entry.findtext(f"{atom}summary") or "").split()),
                "citationCount": None,
                "journal": None,
                "publicationDate": published or None,
            }
        )
    return records


def _is_date_valid(p_date, p_year, cutoff_str) -> bool:
    if not cutoff_str:
        return True
    try:
        c_year, c_month = map(int, cutoff_str.split("-"))
        cutoff_dt = datetime.datetime(c_year, c_month, 1)
        if p_date:
            try:
                return datetime.datetime.strptime(p_date, "%Y-%m-%d") < cutoff_dt
            except ValueError:
                pass
        if p_year:
            return p_year < c_year or (p_year == c_year and c_month > 1)
        return True
    except Exception:
        return True


def _same_title(a: str, b: str) -> bool:
    """Whether two titles name the same paper.

    A plain similarity score is not enough: long titles that differ in one key
    word ("... for Image/Speech Recognition") score above 90.
    """
    words_a = re.findall(r"\w+", a.lower())
    words_b = re.findall(r"\w+", b.lower())
    if not words_a or not words_b:
        return False
    if "".join(words_a) == "".join(words_b):
        return True
    # One index may drop the subtitle.
    short, long = sorted((words_a, words_b), key=len)
    if len(short) >= 4 and long[: len(short)] == short:
        return True

    def covered(words, others):
        return all(max(fuzz.ratio(w, o) for o in others) >= 80 for w in words)

    return (
        fuzz.ratio(a.lower(), b.lower()) >= 90
        and covered(words_a, words_b)
        and covered(words_b, words_a)
    )


def _best_match(
    records: List[Dict], title: str, year_hint, cutoff_date
) -> Optional[Dict]:
    best, best_rank = None, None
    for r in records:
        if not r.get("title"):
            continue
        if not _is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
            continue
        if not _same_title(title, r["title"]):
            continue
        # A record without an abstract is discarded later, so rank it last. An
        # index can list one paper several times: prefer the most cited entry.
        rank = (
            bool(r.get("abstract")),
            fuzz.ratio(title.lower(), r["title"].lower()),
            r.get("citationCount") or 0,
            r.get("year") == year_hint,
        )
        if best_rank is None or rank > best_rank:
            best, best_rank = r, rank
    return best


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    """Find a paper by title. Returns None only if no index confirms it."""
    cache_path = cache_path_for(["paper", title_query, year_hint, cutoff_date])
    cached = read_cache(cache_path)
    if cached is not None:
        return cached
    if (title_query, cutoff_date) in _unconfirmed:
        return None

    # Without a key Semantic Scholar mostly answers 429, so try it last.
    sources = [_search_openalex, _search_arxiv]
    sources.insert(0 if S2_API_KEY else 2, _search_s2)

    failures = []
    for search in sources:
        try:
            records = search(title_query)
        except LookupFailed as e:
            failures.append(str(e))
            continue
        except Exception as e:
            failures.append(f"{search.__name__}: {e}")
            continue
        match = _best_match(records, title_query, year_hint, cutoff_date)
        if match and match.get("abstract"):
            write_cache(cache_path, match)
            return match

    _unconfirmed.add((title_query, cutoff_date))
    note = f" ({'; '.join(failures)})" if failures else ""
    print(f"      ⚠️ Not cited, no index confirmed it: '{title_query}'{note}")
    return None
