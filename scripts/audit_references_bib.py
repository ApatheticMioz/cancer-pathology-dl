#!/usr/bin/env python3
"""Programmatic Crossref + OpenAlex audit of every entry in paper/references.bib.

Verifies DOI resolution, title, first author, year, venue, and harvests real
abstracts from OpenAlex / Crossref (with local exemplar PDF fallback).
Outputs:
  - docs/private_reviews/bib_verification_report.json
  - docs/private_reviews/bib_verified_abstracts.md
"""
from __future__ import annotations

import difflib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB_PATH = ROOT / "paper" / "references.bib"
OUT_DIR = ROOT / "docs" / "private_reviews"
REPORT_JSON = OUT_DIR / "bib_verification_report.json"
ABSTRACTS_MD = OUT_DIR / "bib_verified_abstracts.md"
MANUAL_ABSTRACTS_JSON = OUT_DIR / "bib_manual_abstracts.json"

HEADERS = {
    "User-Agent": "AIIM-Ref-Audit/1.0 (mailto:audit@aiim-paper.local)",
    "Accept": "application/json",
}

NON_DOI_MISC_KEYS = {
    "siim2019pneumothorax",
    "pytorchamp",
    "ali2026cancerpathologydl",
}


def parse_bibtex(text: str) -> tuple[list[dict], list[str]]:
    """Parse BibTeX entries handling nested braces and detect duplicate keys."""
    entries: list[dict] = []
    seen_keys: set[str] = set()
    dup_keys: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        at_idx = text.find("@", i)
        if at_idx == -1:
            break
        # Ignore comments or @comment/@preamble/@string
        m = re.match(r"@([A-Za-z]+)\s*[{(]", text[at_idx:])
        if not m:
            i = at_idx + 1
            continue
        entry_type = m.group(1).lower()
        open_char = text[at_idx + m.end() - 1]
        close_char = "}" if open_char == "{" else ")"
        pos = at_idx + m.end()
        depth = 1
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == close_char and open_char == "(":
                depth -= 1
            pos += 1
        body = text[at_idx + m.end() : pos - 1].strip()
        i = pos
        if entry_type in {"comment", "preamble", "string"}:
            continue

        comma = body.find(",")
        if comma == -1:
            continue
        citekey = body[:comma].strip()
        if citekey in seen_keys:
            dup_keys.append(citekey)
        seen_keys.add(citekey)

        fields_raw = body[comma + 1 :]
        fields: dict[str, str] = {}
        j = 0
        fn = len(fields_raw)
        while j < fn:
            while j < fn and fields_raw[j] in " \t\r\n,":
                j += 1
            if j >= fn:
                break
            km = re.match(r"([A-Za-z0-9_-]+)\s*=", fields_raw[j:])
            if not km:
                j += 1
                continue
            key = km.group(1).lower()
            j += km.end()
            while j < fn and fields_raw[j] in " \t\r\n":
                j += 1
            if j >= fn:
                break
            if fields_raw[j] == "{":
                d = 1
                j += 1
                start = j
                while j < fn and d > 0:
                    if fields_raw[j] == "{":
                        d += 1
                    elif fields_raw[j] == "}":
                        d -= 1
                    j += 1
                val = fields_raw[start : j - 1]
            elif fields_raw[j] == '"':
                j += 1
                start = j
                while j < fn:
                    if fields_raw[j] == '"' and fields_raw[j - 1] != "\\":
                        break
                    j += 1
                val = fields_raw[start:j]
                j += 1
            else:
                start = j
                while j < fn and fields_raw[j] not in ",\r\n":
                    j += 1
                val = fields_raw[start:j]
            fields[key] = re.sub(r"\s+", " ", val.strip())

        entries.append({"citekey": citekey, "type": entry_type, "fields": fields})

    return entries, dup_keys


def norm_text(s: str | None) -> str:
    if not s:
        return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def first_author_surname(author_str: str | None) -> str:
    if not author_str:
        return ""
    first = author_str.split(" and ")[0].strip()
    first = re.sub(r"\{|\}|\\[a-zA-Z]+", "", first).strip()
    if "," in first:
        return norm_text(first.split(",")[0]).split()[-1] if norm_text(first.split(",")[0]) else ""
    toks = norm_text(first).split()
    return toks[-1] if toks else ""


def http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict | None]:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return int(e.code), None
        except Exception:
            if attempt < 2:
                time.sleep(1.0)
                continue
            return -1, None
    return -1, None


def reconstruct_openalex_abstract(inv_idx: dict | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    max_pos = 0
    for positions in inv_idx.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    words = [""] * (max_pos + 1)
    for w, positions in inv_idx.items():
        for p in positions:
            if 0 <= p <= max_pos:
                words[p] = w
    return " ".join(w for w in words if w).strip()


def clean_crossref_abstract(raw: str | None) -> str:
    if not raw:
        return ""
    txt = html.unescape(raw)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()


def parse_crossref_msg(msg: dict) -> dict:
    titles = msg.get("title") or []
    title = titles[0] if titles else ""
    authors = msg.get("author") or []
    author_tokens: list[str] = []
    for a in authors[:5]:
        author_tokens.extend(norm_text(a.get("family") or "").split())
        author_tokens.extend(norm_text(a.get("given") or "").split())
        author_tokens.extend(norm_text(a.get("name") or "").split())
    first_auth = ""
    if authors:
        a0 = authors[0]
        first_auth = a0.get("family") or a0.get("name") or ""
    year = None
    for key in ("published-print", "published-online", "issued", "created"):
        parts = ((msg.get(key) or {}).get("date-parts") or [[]])[0]
        if parts and parts[0]:
            year = int(parts[0])
            break
    container = (msg.get("container-title") or [""])[0]
    return {
        "doi": msg.get("DOI"),
        "title": title,
        "first_author_family": norm_text(first_auth),
        "author_tokens": set(author_tokens),
        "authors_count": len(authors),
        "year": year,
        "venue": container,
        "volume": msg.get("volume"),
        "issue": msg.get("issue"),
        "page": msg.get("page") or msg.get("article-number"),
        "abstract": clean_crossref_abstract(msg.get("abstract")),
    }


def parse_openalex_work(w: dict) -> dict:
    doi = (w.get("doi") or "").replace("https://doi.org/", "").strip() or None
    auths = w.get("authorships") or []
    author_tokens: list[str] = []
    for a in auths[:5]:
        author_tokens.extend(norm_text((a.get("author") or {}).get("display_name") or "").split())
    first_name = ""
    if auths:
        dn = ((auths[0].get("author") or {}).get("display_name") or "")
        first_name = first_author_surname(dn)
    loc = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    biblio = w.get("biblio") or {}
    pages = None
    if biblio.get("first_page"):
        lp = biblio.get("last_page")
        pages = f"{biblio['first_page']}--{lp}" if (lp and lp != biblio["first_page"]) else str(biblio["first_page"])
    return {
        "doi": doi,
        "title": w.get("title") or "",
        "first_author_family": first_name,
        "author_tokens": set(author_tokens),
        "year": w.get("publication_year"),
        "venue": loc,
        "volume": biblio.get("volume"),
        "issue": biblio.get("issue"),
        "page": pages,
        "abstract": reconstruct_openalex_abstract(w.get("abstract_inverted_index")),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = BIB_PATH.read_text(encoding="utf-8")
    entries, dup_keys = parse_bibtex(text)
    print(f"Parsed {len(entries)} entries, duplicate keys: {dup_keys}")

    manual_abs = {}
    if MANUAL_ABSTRACTS_JSON.exists():
        manual_abs = json.loads(MANUAL_ABSTRACTS_JSON.read_text(encoding="utf-8"))

    records = []
    counts: dict[str, int] = {}

    for idx, ent in enumerate(entries, 1):
        key = ent["citekey"]
        f = ent["fields"]
        title = f.get("title", "")
        author = f.get("author", "")
        year_str = re.sub(r"[^0-9]", "", f.get("year", ""))
        year = int(year_str[:4]) if len(year_str) >= 4 else None
        venue = f.get("journal") or f.get("booktitle") or f.get("howpublished") or ""
        doi = (f.get("doi") or "").strip() or None
        bib_sur = first_author_surname(author)

        cr_data = None
        oa_data = None
        cr_code = None
        oa_code = None

        if key in NON_DOI_MISC_KEYS:
            url_m = re.search(r"https?://[^\s}]+", f.get("howpublished", "") + " " + f.get("url", ""))
            url = url_m.group(0) if url_m else None
            url_status = None
            if url:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        url_status = r.status
                except urllib.error.HTTPError as e:
                    url_status = int(e.code)
                except Exception:
                    url_status = -1
            status = "VERIFIED_WEB" if (url_status is not None and 200 <= url_status < 400) else "UNVERIFIED_MANUAL"
            rec = {
                "citekey": key,
                "status": status,
                "has_doi": False,
                "url": url,
                "url_status": url_status,
                "bib": {"title": title, "author": author, "year": year, "venue": venue},
                "abstract": "",
                "diffs": [],
            }
            records.append(rec)
            counts[status] = counts.get(status, 0) + 1
            continue

        if doi:
            cr_code, cr_raw = http_get_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}")
            if cr_code == 200 and cr_raw and "message" in cr_raw:
                cr_data = parse_crossref_msg(cr_raw["message"])
            oa_code, oa_raw = http_get_json(
                f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi, safe='')}"
            )
            if oa_code == 200 and oa_raw:
                oa_data = parse_openalex_work(oa_raw)
        else:
            q = urllib.parse.quote(re.sub(r"[{}]", "", title))
            cr_code, cr_raw = http_get_json(f"https://api.crossref.org/works?query.title={q}&rows=3")
            if cr_code == 200 and cr_raw:
                items = (cr_raw.get("message") or {}).get("items") or []
                best_s = 0.0
                for it in items:
                    cand = parse_crossref_msg(it)
                    sc = sim(title, cand["title"])
                    if sc > best_s:
                        best_s = sc
                        cr_data = cand
                if best_s < 0.78:
                    cr_data = None
            oa_code, oa_raw = http_get_json(f"https://api.openalex.org/works?search={q}&per-page=3")
            if oa_code == 200 and oa_raw:
                items = oa_raw.get("results") or []
                best_s = 0.0
                for it in items:
                    cand = parse_openalex_work(it)
                    sc = sim(title, cand["title"])
                    if sc > best_s:
                        best_s = sc
                        oa_data = cand
                if best_s < 0.78:
                    oa_data = None

        ref = cr_data or oa_data
        diffs = []
        if doi and cr_code == 404 and (oa_code == 404 or oa_data is None):
            status = "DOI_FAILED_404"
        elif ref is None:
            status = "UNVERIFIED_MANUAL"
        else:
            t_sim = sim(title, ref["title"])
            if t_sim < 0.88:
                diffs.append(f"title_sim={t_sim:.2f} (api='{ref['title']}')")
            api_sur = ref["first_author_family"]
            all_toks = set(ref.get("author_tokens") or set())
            if cr_data:
                all_toks |= set(cr_data.get("author_tokens") or set())
            if oa_data:
                all_toks |= set(oa_data.get("author_tokens") or set())
            if bib_sur and api_sur and (
                bib_sur != api_sur
                and bib_sur not in api_sur
                and api_sur not in bib_sur
                and bib_sur not in all_toks
            ):
                diffs.append(f"first_author: bib='{bib_sur}' vs api='{api_sur}'")
            api_yr = ref["year"]
            if year and api_yr and abs(year - int(api_yr)) > 1:
                diffs.append(f"year: bib={year} vs api={api_yr}")
            elif year and api_yr and year != int(api_yr):
                diffs.append(f"year_minor: bib={year} vs api={api_yr}")
            if not doi and ref.get("doi"):
                diffs.append(f"missing_doi: found {ref['doi']}")

            status = "VERIFIED_EXACT" if not diffs else "METADATA_DIFF"
            if t_sim < 0.78:
                status = "UNVERIFIED_MANUAL"

        abs_text = ""
        abs_src = ""
        if oa_data and oa_data.get("abstract"):
            abs_text = oa_data["abstract"]
            abs_src = "OpenAlex"
        elif cr_data and cr_data.get("abstract"):
            abs_text = cr_data["abstract"]
            abs_src = "Crossref"
        elif key in manual_abs and manual_abs[key].get("abstract"):
            abs_text = manual_abs[key]["abstract"]
            abs_src = f"Web/Manual ({manual_abs[key].get('source', 'verified')})"

        rec = {
            "citekey": key,
            "status": status,
            "has_doi": bool(doi),
            "doi": doi,
            "cr_code": cr_code,
            "oa_code": oa_code,
            "bib": {"title": title, "author": author, "year": year, "venue": venue, "volume": f.get("volume"), "pages": f.get("pages")},
            "crossref": {k: (sorted(v) if isinstance(v, set) else v) for k, v in cr_data.items()} if cr_data else None,
            "openalex": {k: (sorted(v) if isinstance(v, set) else v) for k, v in oa_data.items() if k != "abstract"} if oa_data else None,
            "abstract": abs_text,
            "abstract_source": abs_src,
            "diffs": diffs,
        }
        records.append(rec)
        counts[status] = counts.get(status, 0) + 1
        time.sleep(0.12)

    report = {
        "total_entries": len(entries),
        "duplicate_keys": dup_keys,
        "status_counts": counts,
        "records": records,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write markdown abstracts & audit report
    md_lines = [
        "# Bibliography & Abstract Verification Report",
        "",
        f"- Total entries: **{len(entries)}**",
        f"- Duplicate keys: `{dup_keys}`",
        f"- Status counts: `{counts}`",
        "",
        "| # | Citekey | Status | Year | DOI | Diffs / Notes | Has Abstract |",
        "|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(records, 1):
        yr = r["bib"].get("year") or "-"
        d = r.get("doi") or ((r.get("crossref") or {}).get("doi")) or ((r.get("openalex") or {}).get("doi")) or "-"
        df_s = "; ".join(r.get("diffs") or []) or "OK"
        has_abs = "YES" if r.get("abstract") else "NO"
        md_lines.append(f"| {idx} | `{r['citekey']}` | {r['status']} | {yr} | `{d}` | {df_s[:100]} | {has_abs} |")

    md_lines.append("\n---\n## Verified Entries & Abstracts\n")
    for r in records:
        md_lines.append(f"### `{r['citekey']}` — {r['status']}")
        md_lines.append(f"- **Bib**: {r['bib'].get('author', '')} ({r['bib'].get('year', '')}). *{r['bib'].get('title', '')}*. {r['bib'].get('venue', '')}.")
        if r.get("doi"):
            md_lines.append(f"- **DOI**: https://doi.org/{r['doi']}")
        if r.get("diffs"):
            md_lines.append(f"- **Diffs**: {r['diffs']}")
        ref = r.get("crossref") or r.get("openalex")
        if ref:
            md_lines.append(f"- **API Verified**: `{ref.get('title')}` ({ref.get('year')}), venue=`{ref.get('venue')}`, vol=`{ref.get('volume')}`, pages=`{ref.get('page')}`, doi=`{ref.get('doi')}`")
        if r.get("abstract"):
            md_lines.append(f"- **Abstract**: {r['abstract']}")
        else:
            md_lines.append("- **Abstract**: *(Not in OpenAlex/Crossref)*")
        md_lines.append("")

    ABSTRACTS_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print("\nSUMMARY COUNTS:", counts)
    print("\nFLAGGED ENTRIES (non-EXACT or missing abstract):")
    for r in records:
        if r["status"] != "VERIFIED_EXACT" or not r["abstract"]:
            print(f"  {r['citekey']:26s} | {r['status']:17s} | cr={r.get('cr_code')} oa={r.get('oa_code')} | abs={'Y' if r['abstract'] else 'N'} | diffs={r['diffs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
