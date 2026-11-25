"""Enhanced Wikipedia scraper for Challenge 1 + Challenge 2.

It keeps the population table from the original project and adds introductory article text
for each location using the public MediaWiki API. It writes:
  data/wikipedia_data.csv          structured table + article introductions
  data/wikipedia_documents.jsonl   separate, citable RAG documents
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

POPULATION_PAGE_URL = (
    "https://en.wikipedia.org/wiki/"
    "List_of_countries_and_dependencies_by_population"
)
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_CSV = DATA_DIR / "wikipedia_data.csv"
DOCUMENTS_PATH = DATA_DIR / "wikipedia_documents.jsonl"

# TextExtracts can return multiple pages only with exintro=1, up to 20 pages.
API_BATCH_SIZE = 20
PAUSE_BETWEEN_BATCHES = 7.0  # Stay below conservative unauthenticated request rates
MAX_ARTICLE_CHARACTERS = 20_000
MAX_API_RETRIES = 6
RETRY_BASE_SECONDS = 5.0

# Load optional scraper settings (including a contact string for the User-Agent).
load_dotenv(BASE_DIR / ".env")


def create_session() -> requests.Session:
    """Create one reusable session with a descriptive, configurable User-Agent."""
    session = requests.Session()
    contact = os.getenv("WIKIPEDIA_CONTACT", "").strip()
    if contact:
        user_agent = f"WikipediaRAGStudentProject/1.1 ({contact})"
    else:
        user_agent = (
            "WikipediaRAGStudentProject/1.1 "
            "(educational data-mining project; set WIKIPEDIA_CONTACT in .env)"
        )
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
    )
    return session


def clean_cell(value: str) -> str:
    """Remove Wikipedia citation markers and tidy a table cell."""
    value = re.sub(r"\[.*?\]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _find_column(columns: list[str], patterns: tuple[str, ...]) -> str | None:
    """Find a column by matching one of its lowercase name fragments."""
    for column in columns:
        lowered = column.casefold()
        if any(pattern in lowered for pattern in patterns):
            return column
    return None


def normalize_population_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a population CSV/table to the column names used by the app."""
    df = df.copy()
    df.columns = [clean_cell(str(column)) for column in df.columns]

    location_col = _find_column(
        list(df.columns), ("location", "country or dependency", "country/dependency")
    )
    population_col = _find_column(list(df.columns), ("population",))
    share_col = _find_column(list(df.columns), ("% of world", "world population", "world share"))
    date_col = _find_column(list(df.columns), ("date",))
    source_col = _find_column(list(df.columns), ("source",))

    if location_col is None or population_col is None:
        raise ValueError(
            "The table must contain a location/country column and a population column. "
            f"Columns found: {list(df.columns)}"
        )

    rename = {location_col: "Location", population_col: "Population"}
    if share_col:
        rename[share_col] = "% of world"
    if date_col:
        rename[date_col] = "Date"
    if source_col:
        rename[source_col] = "Source"
    df = df.rename(columns=rename)

    for optional in ("% of world", "Date", "Source"):
        if optional not in df.columns:
            df[optional] = pd.NA

    df["Location"] = df["Location"].astype("string").str.strip()
    df["Population"] = pd.to_numeric(
        df["Population"].astype("string").str.replace(r"[^0-9]", "", regex=True),
        errors="coerce",
    )
    df["% of world"] = pd.to_numeric(
        df["% of world"]
        .astype("string")
        .str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    df["Date"] = df["Date"].astype("string").replace("<NA>", pd.NA).str.strip()
    df["Source"] = df["Source"].astype("string").replace("<NA>", pd.NA).str.strip()

    df = df.dropna(subset=["Location", "Population"])
    df = df[df["Location"].str.casefold() != "world"]
    df = df.drop_duplicates(subset=["Location"]).reset_index(drop=True)
    df["Population"] = df["Population"].astype("int64")

    # Keep these core fields first, followed by any extra columns from Wikipedia.
    core = ["Location", "Population", "% of world", "Date", "Source"]
    remaining = [column for column in df.columns if column not in core]
    return df[core + remaining]


def scrape_population_table(session: requests.Session) -> pd.DataFrame:
    """Download and parse the main Wikipedia population table."""
    response = session.get(POPULATION_PAGE_URL, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    tables = soup.find_all("table", class_="wikitable")
    if not tables:
        raise RuntimeError(
            "No Wikipedia table with class 'wikitable' was found. "
            "The page structure may have changed."
        )

    chosen_table = None
    chosen_headers: list[str] = []
    for table in tables:
        rows = table.find_all("tr")
        for header_row in rows[:3]:
            headers = [
                clean_cell(cell.get_text(" ", strip=True))
                for cell in header_row.find_all("th")
            ]
            lowered = [header.casefold() for header in headers]
            has_location = any(
                "location" in header or "country" in header for header in lowered
            )
            has_population = any("population" in header for header in lowered)
            if has_location and has_population:
                chosen_table = table
                chosen_headers = headers
                break
        if chosen_table is not None:
            break

    if chosen_table is None:
        raise RuntimeError(
            "A wikitable was found, but no table with location and population headers was found."
        )

    records: list[list[str]] = []
    rows = chosen_table.find_all("tr")
    header_row_index = None
    for index, row in enumerate(rows):
        row_headers = [row_cell.get_text(" ", strip=True) for row_cell in row.find_all("th")]
        if row_headers and len(row_headers) == len(chosen_headers):
            header_row_index = index
            break
    if header_row_index is None:
        raise RuntimeError("Could not identify the population table's header row.")

    for row in rows[header_row_index + 1 :]:
        cells = [
            clean_cell(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"])
        ]
        if len(cells) == len(chosen_headers):
            records.append(cells)

    if not records:
        raise RuntimeError("The population table was found, but no data rows were extracted.")

    raw_df = pd.DataFrame(records, columns=chosen_headers)
    df = normalize_population_dataframe(raw_df)
    if len(df) < 100:
        raise RuntimeError(
            f"Only {len(df)} valid population rows were found. "
            "This is lower than expected; check whether Wikipedia changed its table."
        )
    return df


def _clean_article_extract(text: str) -> str:
    """Clean a plain-text MediaWiki extract without removing article content."""
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\[citation needed\]", "", text, flags=re.IGNORECASE)

    # Reference lists and external-link lists add noise to a Q&A corpus.
    end_sections = re.compile(
        r"\n=+\s*(references|notes|external links|further reading|bibliography)\s*=+.*\Z",
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = end_sections.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:MAX_ARTICLE_CHARACTERS]


def _canonical_title(title: str, aliases: dict[str, str]) -> str:
    """Follow API normalization/redirect aliases (case-insensitively)."""
    current = title
    for _ in range(6):
        next_title = aliases.get(current.casefold())
        if not next_title or next_title.casefold() == current.casefold():
            break
        current = next_title
    return current


def _retry_after_seconds(response: requests.Response | None, attempt: int) -> float:
    """Read Retry-After when available; otherwise use exponential backoff."""
    retry_after = response.headers.get("Retry-After", "") if response is not None else ""
    try:
        wait_seconds = float(retry_after)
    except (TypeError, ValueError):
        wait_seconds = RETRY_BASE_SECONDS * (2 ** attempt)
    return min(max(wait_seconds, RETRY_BASE_SECONDS), 120.0)


def _mediawiki_error(payload: dict[str, Any]) -> tuple[str, str] | None:
    """Return (code, message) for both legacy and modern MediaWiki JSON errors."""
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("code", "unknownerror")), str(
            error.get("info", error.get("message", "MediaWiki API error"))
        )

    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        first = errors[0]
        if isinstance(first, dict):
            return str(first.get("code", "unknownerror")), str(
                first.get("text", first.get("message", first))
            )

    return None


def fetch_page_extracts(
    session: requests.Session,
    titles: list[str],
    *,
    batch_size: int = API_BATCH_SIZE,
    pause_seconds: float = PAUSE_BETWEEN_BATCHES,
) -> dict[str, dict[str, str]]:
    """Fetch plain-text article introductions in batches using the MediaWiki API.

    IMPORTANT: MediaWiki TextExtracts only returns multiple page extracts in one
    request when exintro=1 is set. That returns each page introduction (lead
    section), not the complete article. The maximum exlimit is 20, so batches
    are capped at 20. Without exintro=1, the API returns only one extract per
    request, which caused the earlier one-article-per-batch behavior.

    MediaWiki can report rate limits as either HTTP 429 or a JSON API error with
    HTTP 200. Both cases are detected and retried. Results are keyed by the
    exact title supplied in ``titles``.
    """
    results: dict[str, dict[str, str]] = {}
    unique_titles = list(dict.fromkeys(title.strip() for title in titles if title.strip()))
    retryable_api_codes = {"ratelimited", "maxlag", "readonly", "unknownerror"}

    for start in range(0, len(unique_titles), batch_size):
        batch = unique_titles[start : start + batch_size]
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "extracts",
            "exintro": 1,
            "exlimit": 20,
            "explaintext": 1,
            "exsectionformat": "plain",
            "redirects": 1,
            "maxlag": 5,
            "titles": "|".join(batch),
        }

        payload: dict[str, Any] | None = None
        for attempt in range(MAX_API_RETRIES + 1):
            response: requests.Response | None = None
            try:
                response = session.get(WIKIPEDIA_API_URL, params=params, timeout=45)

                if response.status_code in (429, 503) or response.status_code >= 500:
                    wait_seconds = _retry_after_seconds(response, attempt)
                    if attempt >= MAX_API_RETRIES:
                        response.raise_for_status()
                    print(
                        f"Wikipedia returned HTTP {response.status_code}. "
                        f"Waiting {wait_seconds:.0f}s before retry "
                        f"{attempt + 1}/{MAX_API_RETRIES}..."
                    )
                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()
                try:
                    candidate = response.json()
                except ValueError as exc:
                    raise RuntimeError("Wikipedia returned a response that was not valid JSON.") from exc

                api_error = _mediawiki_error(candidate)
                if api_error:
                    error_code, error_message = api_error
                    if error_code in retryable_api_codes and attempt < MAX_API_RETRIES:
                        wait_seconds = _retry_after_seconds(response, attempt)
                        print(
                            f"Wikipedia API error '{error_code}': {error_message}. "
                            f"Waiting {wait_seconds:.0f}s before retry "
                            f"{attempt + 1}/{MAX_API_RETRIES}..."
                        )
                        time.sleep(wait_seconds)
                        continue
                    raise RuntimeError(
                        f"Wikipedia API error '{error_code}': {error_message}"
                    )

                payload = candidate
                break

            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt >= MAX_API_RETRIES:
                    raise RuntimeError(
                        f"Network failure after {MAX_API_RETRIES + 1} attempts: {exc}"
                    ) from exc
                wait_seconds = RETRY_BASE_SECONDS * (2 ** attempt)
                wait_seconds = min(wait_seconds, 120.0)
                print(
                    f"Temporary network problem: {exc}. Waiting {wait_seconds:.0f}s "
                    f"before retry {attempt + 1}/{MAX_API_RETRIES}..."
                )
                time.sleep(wait_seconds)

        if payload is None:
            raise RuntimeError("Wikipedia API request ended without a usable response.")

        query = payload.get("query")
        if not isinstance(query, dict):
            raise RuntimeError(
                "Wikipedia response did not contain query data. "
                f"Response keys: {list(payload.keys())}"
            )

        aliases: dict[str, str] = {}
        for item in query.get("normalized", []) + query.get("redirects", []):
            aliases[str(item["from"]).casefold()] = str(item["to"])

        pages_by_title = {
            str(page.get("title", "")).casefold(): page
            for page in query.get("pages", [])
            if page.get("title")
        }

        batch_found = 0
        for requested_title in batch:
            resolved = _canonical_title(requested_title, aliases)
            page = pages_by_title.get(resolved.casefold())
            if not page or page.get("missing"):
                continue

            page_title = str(page.get("title", requested_title))
            extract = _clean_article_extract(str(page.get("extract", "")))
            if not extract:
                continue

            page_url = (
                "https://en.wikipedia.org/wiki/"
                + quote(page_title.replace(" ", "_"), safe="()_,:-")
            )
            results[requested_title] = {
                "page_title": page_title,
                "url": page_url,
                "text": extract,
            }
            batch_found += 1

        completed = min(start + batch_size, len(unique_titles))
        print(
            f"Checked {completed}/{len(unique_titles)} titles; "
            f"retrieved {batch_found} articles in this batch "
            f"({len(results)} total)."
        )
        if completed < len(unique_titles) and pause_seconds > 0:
            time.sleep(pause_seconds)

    return results


def _format_population_fact(row: pd.Series) -> str:
    """Turn one structured table row into a short searchable text passage."""
    location = str(row["Location"])
    population = f"{int(row['Population']):,}"
    share_value = row.get("% of world")
    date_value = row.get("Date")
    source_value = row.get("Source")

    parts = [
        f"The Wikipedia population table lists {location} with a population of {population}."
    ]
    if pd.notna(share_value):
        parts.append(f"This is {float(share_value):g}% of the world population in the table.")
    if pd.notna(date_value) and str(date_value).strip():
        parts.append(f"The estimate or reference date shown is {str(date_value).strip()}.")
    if pd.notna(source_value) and str(source_value).strip():
        parts.append(f"The table describes the figure as: {str(source_value).strip()}.")
    return " ".join(parts)


def build_documents(
    df: pd.DataFrame,
    article_extracts: dict[str, dict[str, str]],
    overview_extract: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Build separate population-table and article documents with source metadata."""
    enriched = df.copy()
    article_titles: list[str] = []
    article_urls: list[str] = []
    article_texts: list[str] = []
    documents: list[dict[str, Any]] = []
    missing: list[str] = []

    for _, row in enriched.iterrows():
        location = str(row["Location"])
        fact_text = _format_population_fact(row)
        slug = re.sub(r"[^a-z0-9]+", "-", location.casefold()).strip("-")

        # This document cites the population-list page, not the country article.
        documents.append(
            {
                "id": f"population-{slug}",
                "title": f"Population data: {location}",
                "source_title": "List of countries and dependencies by population",
                "source_url": POPULATION_PAGE_URL,
                "document_type": "population_table",
                "text": fact_text,
                "location": location,
            }
        )

        article = article_extracts.get(location)
        if article:
            page_title = article["page_title"]
            page_url = article["url"]
            page_text = article["text"]
            article_titles.append(page_title)
            article_urls.append(page_url)
            article_texts.append(page_text)

            documents.append(
                {
                    "id": f"article-{slug}",
                    "title": f"Wikipedia article: {page_title}",
                    "source_title": page_title,
                    "source_url": page_url,
                    "document_type": "country_article",
                    "text": f"Wikipedia article about {location}.\n\n{page_text}",
                    "location": location,
                }
            )
        else:
            article_titles.append("")
            article_urls.append("")
            article_texts.append("")
            missing.append(location)

    enriched["Wikipedia page title"] = article_titles
    enriched["Wikipedia URL"] = article_urls
    enriched["Article text"] = article_texts

    if overview_extract and overview_extract.get("text"):
        documents.append(
            {
                "id": "population-page-overview",
                "title": "Population page overview",
                "source_title": "List of countries and dependencies by population",
                "source_url": overview_extract.get("url", POPULATION_PAGE_URL),
                "document_type": "page_overview",
                "text": overview_extract["text"],
                "location": "World",
            }
        )

    return enriched, documents, missing


def save_documents(documents: list[dict[str, Any]], path: Path = DOCUMENTS_PATH) -> None:
    """Save one JSON object per line (JSONL), ready for the RAG indexer."""
    with path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")


def run_scraper(input_csv: Path | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run the complete scraper, optionally using the supplied CSV as its table."""
    session = create_session()
    if input_csv:
        if not input_csv.exists():
            raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")
        population_df = normalize_population_dataframe(pd.read_csv(input_csv))
        print(f"Loaded {len(population_df)} table rows from {input_csv}")
    else:
        print("Downloading the Wikipedia population table...")
        population_df = scrape_population_table(session)
        print(f"Extracted {len(population_df)} locations from the population table.")

    locations = population_df["Location"].astype(str).tolist()
    print(f"Downloading article introductions for {len(locations)} locations...")
    article_extracts = fetch_page_extracts(session, locations)

    print("Downloading the population page's general text (optional)...")
    try:
        overview_results = fetch_page_extracts(
            session, ["List of countries and dependencies by population"], batch_size=1
        )
        overview = overview_results.get("List of countries and dependencies by population")
    except requests.RequestException as exc:
        # This overview is supplementary: the table facts and country articles
        # are already enough to build the RAG corpus, so do not lose them if
        # Wikipedia rate-limits this final, optional request.
        print(f"Warning: could not fetch the optional overview ({exc}). Continuing without it.")
        overview = None

    enriched_df, documents, missing = build_documents(
        population_df, article_extracts, overview
    )

    csv_output = DATA_DIR / "wikipedia_data.csv"
    enriched_df.to_csv(csv_output, index=False, encoding="utf-8")
    save_documents(documents)

    print("\nScraping completed.")
    print(f"Structured data: {csv_output}")
    print(f"RAG documents:   {DOCUMENTS_PATH}")
    print(f"Population rows: {len(enriched_df)}")
    print(f"RAG documents:   {len(documents)}")
    print(f"Article texts collected: {len(article_extracts)} / {len(locations)}")
    if missing:
        print(f"Article text unavailable for {len(missing)} locations; their population facts remain available.")
        print("First missing titles:", ", ".join(missing[:15]))

    return enriched_df, documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Wikipedia population data and article text.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional existing population CSV. If omitted, the main Wikipedia table is scraped again.",
    )
    args = parser.parse_args()
    run_scraper(args.input_csv)


if __name__ == "__main__":
    main()
