"""
Data normalizers for Indian Legal Agentic RAG.

Normalizes text, dates, legal citations, and other fields
for consistent processing and retrieval.
"""

import re
import unicodedata
from pathlib import Path
from typing import Any
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class NormalizationStats:
    """Statistics from normalization."""
    records_processed: int = 0
    fields_normalized: dict[str, int] = None
    errors: list[str] = None

    def __post_init__(self):
        if self.fields_normalized is None:
            self.fields_normalized = {}
        if self.errors is None:
            self.errors = []


class TextNormalizer:
    """Normalize text fields for consistent processing."""

    # Common legal abbreviations to expand
    LEGAL_ABBREVIATIONS = {
        r"\bSC\b": "Supreme Court",
        r"\bHC\b": "High Court",
        r"\bSCC\b": "Supreme Court Cases",
        r"\bAIR\b": "All India Reporter",
        r"\bS\.C\.C\.\b": "Supreme Court Cases",
        r"\bCr\.?\b": "Criminal",
        r"\bCiv\.?\b": "Civil",
        r"\bApp\.?\b": "Appeal",
        r"\bW\.?P\.?\b": "Writ Petition",
        r"\bSLP\b": "Special Leave Petition",
        r"\bCA\b": "Civil Appeal",
        r"\bCrl\.?\b": "Criminal",
        r"\bArt\.\b": "Article",
        r"\bSec\.\b": "Section",
        r"\bPara\.\b": "Paragraph",
        r"\bCl\.\b": "Clause",
        r"\bSch\.\b": "Schedule",
        r"\bOr\.\b": "Order",
        r"\bJud\.\b": "Judgment",
        r"\bPetr\.\b": "Petitioner",
        r"\bResp\.\b": "Respondent",
        r"\bApplt\.\b": "Appellant",
        r"\bRespd\.\b": "Respondent",
    }

    # Unicode normalization form
    UNICODE_FORM = "NFC"

    def __init__(self, expand_abbreviations: bool = True):
        self.expand_abbreviations = expand_abbreviations
        self._abbrev_patterns = [(re.compile(pattern), repl) for pattern, repl in self.LEGAL_ABBREVIATIONS.items()]

    def normalize(self, text: str | None) -> str | None:
        """Normalize a single text string."""
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return None

        text = str(text)

        # Unicode normalization
        text = unicodedata.normalize(self.UNICODE_FORM, text)

        # Replace smart quotes and dashes
        text = text.replace("‘", "'").replace("’", "'")
        text = text.replace("“", '"').replace("”", '"')
        text = text.replace("–", "-").replace("—", "-")
        text = text.replace("…", "...")

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        text = text.strip()

        # Expand legal abbreviations
        if self.expand_abbreviations:
            for pattern, repl in self._abbrev_patterns:
                text = pattern.sub(repl, text)

        return text

    def normalize_series(self, series: pd.Series) -> pd.Series:
        """Normalize a pandas Series of text."""
        return series.apply(self.normalize)


class DateNormalizer:
    """Normalize date fields to ISO format."""

    # Common Indian legal date formats
    DATE_PATTERNS = [
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%B %d, %Y",
        "%d %B, %Y",
    ]

    def __init__(self):
        self._compiled_patterns = [re.compile(rf"^{re.escape(p.replace('%', '%%'))}$") for p in self.DATE_PATTERNS]

    def normalize(self, date_val: Any) -> str | None:
        """Normalize a date value to ISO format (YYYY-MM-DD)."""
        if date_val is None or (isinstance(date_val, float) and pd.isna(date_val)):
            return None

        if isinstance(date_val, datetime):
            return date_val.strftime("%Y-%m-%d")

        if isinstance(date_val, (int, float)):
            # Assume it's a year
            year = int(date_val)
            if 1900 <= year <= 2100:
                return f"{year}-01-01"
            return None

        date_str = str(date_val).strip()
        if not date_str:
            return None

        # Try parsing with known patterns
        for pattern in self.DATE_PATTERNS:
            try:
                parsed = datetime.strptime(date_str, pattern)
                return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue

        # Try pandas flexible parsing
        try:
            parsed = pd.to_datetime(date_str, dayfirst=True, yearfirst=False)
            return parsed.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass

        logger.warning("date_parse_failed", original=date_str)
        return None

    def normalize_series(self, series: pd.Series) -> pd.Series:
        """Normalize a pandas Series of dates."""
        return series.apply(self.normalize)


class CitationNormalizer:
    """Normalize legal citations to standard formats."""

    # Patterns for Indian legal citations
    SCC_PATTERN = re.compile(r"(\d{4})\s+(\d+)\s+SCC\s+(\d+)", re.IGNORECASE)
    AIR_PATTERN = re.compile(r"AIR\s+(\d{4})\s+(\w+)\s+(\d+)", re.IGNORECASE)
    CASE_NAME_PATTERN = re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+v\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", re.IGNORECASE)

    def normalize_scc(self, citation: str) -> str | None:
        """Normalize SCC citation to standard format: YYYY N SCC M."""
        match = self.SCC_PATTERN.search(citation)
        if match:
            year, volume, page = match.groups()
            return f"{year} {volume} SCC {page}"
        return None

    def normalize_air(self, citation: str) -> str | None:
        """Normalize AIR citation to standard format: AIR YYYY Court Page."""
        match = self.AIR_PATTERN.search(citation)
        if match:
            year, court, page = match.groups()
            return f"AIR {year} {court} {page}"
        return None

    def normalize_case_name(self, name: str) -> str | None:
        """Normalize case name to standard format: Petitioner v. Respondent."""
        match = self.CASE_NAME_PATTERN.search(name)
        if match:
            petitioner, respondent = match.groups()
            return f"{petitioner} v. {respondent}"
        return None

    def extract_citations(self, text: str) -> dict[str, list[str]]:
        """Extract all recognized citations from text."""
        citations = {"scc": [], "air": [], "case_names": []}

        for match in self.SCC_PATTERN.finditer(text):
            citations["scc"].append(self.normalize_scc(match.group()))

        for match in self.AIR_PATTERN.finditer(text):
            citations["air"].append(self.normalize_air(match.group()))

        for match in self.CASE_NAME_PATTERN.finditer(text):
            citations["case_names"].append(self.normalize_case_name(match.group()))

        # Deduplicate
        for key in citations:
            citations[key] = list(dict.fromkeys(citations[key]))

        return citations


class StatuteNormalizer:
    """Normalize statute references."""

    SECTION_PATTERN = re.compile(r"(?:Section|Sec\.?|S\.)\s*(\d+[A-Z]?)", re.IGNORECASE)
    ARTICLE_PATTERN = re.compile(r"(?:Article|Art\.?)\s*(\d+[A-Z]?)", re.IGNORECASE)
    ACT_PATTERN = re.compile(r"(?:Act|Act,?)\s+(?:of\s+)?(\d{4})", re.IGNORECASE)

    def normalize_section(self, ref: str) -> str | None:
        """Normalize section reference to 'Section N' format."""
        match = self.SECTION_PATTERN.search(ref)
        if match:
            return f"Section {match.group(1)}"
        return None

    def normalize_article(self, ref: str) -> str | None:
        """Normalize article reference to 'Article N' format."""
        match = self.ARTICLE_PATTERN.search(ref)
        if match:
            return f"Article {match.group(1)}"
        return None

    def extract_statute_refs(self, text: str) -> dict[str, list[str]]:
        """Extract statute references from text."""
        refs = {"sections": [], "articles": [], "acts": []}

        for match in self.SECTION_PATTERN.finditer(text):
            refs["sections"].append(self.normalize_section(match.group()))

        for match in self.ARTICLE_PATTERN.finditer(text):
            refs["articles"].append(self.normalize_article(match.group()))

        for match in self.ACT_PATTERN.finditer(text):
            refs["acts"].append(match.group(1))

        for key in refs:
            refs[key] = list(dict.fromkeys(refs[key]))

        return refs


class DatasetNormalizer:
    """Normalize entire datasets."""

    def __init__(self):
        self.text_normalizer = TextNormalizer()
        self.date_normalizer = DateNormalizer()
        self.citation_normalizer = CitationNormalizer()
        self.statute_normalizer = StatuteNormalizer()
        self.stats = NormalizationStats()

    def normalize_indiclegalqa(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize IndicLegalQA dataset."""
        logger.info("normalizing_indiclegalqa", records=len(df))
        df = df.copy()

        # Normalize text fields
        text_fields = ["question", "answer", "context"]
        for field in text_fields:
            if field in df.columns:
                df[field] = self.text_normalizer.normalize_series(df[field])
                self.stats.fields_normalized[field] = int(df[field].notna().sum())

        # Normalize date fields
        date_fields = ["date", "judgment_date"]
        for field in date_fields:
            if field in df.columns:
                df[field] = self.date_normalizer.normalize_series(df[field])
                self.stats.fields_normalized[field] = int(df[field].notna().sum())

        # Extract citations from answers
        if "answer" in df.columns:
            df["extracted_citations"] = df["answer"].apply(
                lambda x: self.citation_normalizer.extract_citations(x) if pd.notna(x) else {}
            )
            df["extracted_statute_refs"] = df["answer"].apply(
                lambda x: self.statute_normalizer.extract_statute_refs(x) if pd.notna(x) else {}
            )

        self.stats.records_processed = len(df)
        logger.info("normalization_complete", stats=self.stats.__dict__)
        return df

    def normalize_statute_candidates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize statute candidates dataset."""
        logger.info("normalizing_statute_candidates", records=len(df))
        df = df.copy()

        if "section_text" in df.columns:
            df["section_text"] = self.text_normalizer.normalize_series(df["section_text"])
            self.stats.fields_normalized["section_text"] = int(df["section_text"].notna().sum())

        if "title" in df.columns:
            df["title"] = self.text_normalizer.normalize_series(df["title"])
            self.stats.fields_normalized["title"] = int(df["title"].notna().sum())

        if "section_number" in df.columns:
            df["section_number"] = df["section_number"].astype(str).str.strip()

        self.stats.records_processed = len(df)
        return df

    def normalize_precedent_candidates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize precedent candidates dataset."""
        logger.info("normalizing_precedent_candidates", records=len(df))
        df = df.copy()

        if "judgment_text" in df.columns:
            df["judgment_text"] = self.text_normalizer.normalize_series(df["judgment_text"])
            self.stats.fields_normalized["judgment_text"] = int(df["judgment_text"].notna().sum())

        if "case_name" in df.columns:
            df["case_name"] = self.text_normalizer.normalize_series(df["case_name"])
            self.stats.fields_normalized["case_name"] = int(df["case_name"].notna().sum())

        if "court" in df.columns:
            df["court"] = self.text_normalizer.normalize_series(df["court"])
            self.stats.fields_normalized["court"] = int(df["court"].notna().sum())

        if "date" in df.columns:
            df["date"] = self.date_normalizer.normalize_series(df["date"])
            self.stats.fields_normalized["date"] = int(df["date"].notna().sum())

        if "citation" in df.columns:
            df["citation"] = self.text_normalizer.normalize_series(df["citation"])
            self.stats.fields_normalized["citation"] = int(df["citation"].notna().sum())

        # Extract citations from judgment text
        if "judgment_text" in df.columns:
            df["extracted_citations"] = df["judgment_text"].apply(
                lambda x: self.citation_normalizer.extract_citations(x) if pd.notna(x) else {}
            )

        self.stats.records_processed = len(df)
        return df

    def normalize_queries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize queries dataset."""
        logger.info("normalizing_queries", records=len(df))
        df = df.copy()

        if "query_text" in df.columns:
            df["query_text"] = self.text_normalizer.normalize_series(df["query_text"])
            self.stats.fields_normalized["query_text"] = int(df["query_text"].notna().sum())

        self.stats.records_processed = len(df)
        return df


def normalize_dataset(df: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
    """Normalize a dataset based on its type."""
    normalizer = DatasetNormalizer()

    normalizers = {
        "indiclegalqa_original": normalizer.normalize_indiclegalqa,
        "indiclegalqa_revised": normalizer.normalize_indiclegalqa,
        "statute_candidates": normalizer.normalize_statute_candidates,
        "precedent_candidates": normalizer.normalize_precedent_candidates,
        "queries": normalizer.normalize_queries,
        "dev_queries": normalizer.normalize_queries,  # Use same normalizer as queries
    }

    func = normalizers.get(dataset_type)
    if not func:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    return func(df)