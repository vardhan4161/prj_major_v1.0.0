"""
Data validators for Indian Legal Agentic RAG.

Validates dataset schemas, checks for missing/malformed fields,
duplicates, and inconsistencies.
"""

import hashlib
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
from collections import Counter

import pandas as pd
import numpy as np

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of a validation check."""
    check_name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    severity: str = "info"  # info, warning, error


@dataclass
class DatasetAuditReport:
    """Comprehensive audit report for a dataset."""
    dataset_name: str
    path: str
    record_count: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    duplicate_count: int
    duplicate_examples: list[dict[str, Any]]
    validation_results: list[ValidationResult]
    schema_info: dict[str, Any]
    hash: str


class BaseValidator:
    """Base validator with common functionality."""

    def __init__(self, df: pd.DataFrame, dataset_name: str):
        self.dataset_name = dataset_name
        self.df = self._sanitize_dataframe(df)
        self.results: list[ValidationResult] = []

    def _sanitize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert any array/list values to strings to avoid hashing issues."""
        df = df.copy()
        for col in df.columns:
            # Check if column contains arrays/lists by sampling more values
            sample = df[col].dropna()
            if len(sample) == 0:
                continue
            # Check multiple samples to be sure
            for val in sample.head(10):
                if isinstance(val, (list, np.ndarray)):
                    logger.warning("converting_array_column", column=col, dataset=self.dataset_name)
                    df[col] = df[col].apply(
                        lambda x: str(x) if isinstance(x, (list, np.ndarray)) else x
                    )
                    break
        return df

    def add_result(self, check_name: str, passed: bool, message: str,
                   details: dict[str, Any] | None = None, severity: str = "info") -> None:
        """Add a validation result."""
        self.results.append(ValidationResult(
            check_name=check_name,
            passed=passed,
            message=message,
            details=details or {},
            severity=severity
        ))

    def compute_hash(self) -> str:
        """Compute hash of the dataset for lineage tracking."""
        # Use a sample for large datasets
        sample = self.df.head(10000).to_json(orient="records")
        return hashlib.sha256(sample.encode()).hexdigest()[:16]

    def check_missing_values(self, required_columns: list[str] | None = None) -> None:
        """Check for missing values in required columns."""
        missing = self.df.isnull().sum()
        missing_dict = missing[missing > 0].to_dict()

        if required_columns:
            for col in required_columns:
                if col not in self.df.columns:
                    self.add_result(
                        f"missing_column_{col}",
                        False,
                        f"Required column '{col}' not found",
                        {"column": col},
                        "error"
                    )
                elif missing_dict.get(col, 0) > 0:
                    self.add_result(
                        f"missing_values_{col}",
                        False,
                        f"Column '{col}' has {missing_dict[col]} missing values",
                        {"column": col, "missing_count": int(missing_dict[col])},
                        "warning"
                    )

        self.add_result(
            "missing_values_summary",
            len(missing_dict) == 0,
            f"Missing values found in {len(missing_dict)} columns" if missing_dict else "No missing values",
            {"missing_counts": missing_dict},
            "warning" if missing_dict else "info"
        )

    def check_duplicates(self, subset: list[str] | None = None,
                         keep: str = "first") -> None:
        """Check for duplicate rows."""
        dup_mask = self.df.duplicated(subset=subset, keep=keep)
        dup_count = int(dup_mask.sum())

        if dup_count > 0:
            dup_examples = self.df[dup_mask].head(5).to_dict("records")
            self.add_result(
                "duplicates",
                False,
                f"Found {dup_count} duplicate rows",
                {"count": dup_count, "examples": dup_examples, "subset": subset},
                "warning"
            )
        else:
            self.add_result(
                "duplicates",
                True,
                "No duplicate rows found",
                {"count": 0},
                "info"
            )

    def check_data_types(self, expected_dtypes: dict[str, str] | None = None) -> None:
        """Check data types match expectations."""
        actual_dtypes = {col: str(dtype) for col, dtype in self.df.dtypes.items()}

        if expected_dtypes:
            mismatches = {}
            for col, expected in expected_dtypes.items():
                if col in actual_dtypes and actual_dtypes[col] != expected:
                    mismatches[col] = {"expected": expected, "actual": actual_dtypes[col]}

            if mismatches:
                self.add_result(
                    "dtype_mismatch",
                    False,
                    f"Data type mismatches in {len(mismatches)} columns",
                    {"mismatches": mismatches},
                    "warning"
                )
            else:
                self.add_result(
                    "dtype_mismatch",
                    True,
                    "All data types match expectations",
                    {},
                    "info"
                )

        self.add_result(
            "dtype_summary",
            True,
            "Data types recorded",
            {"dtypes": actual_dtypes},
            "info"
        )

    def check_date_consistency(self, date_columns: list[str]) -> None:
        """Check for inconsistent date formats/spellings."""
        issues = {}

        for col in date_columns:
            if col not in self.df.columns:
                continue

            # Try to parse dates
            sample_vals = self.df[col].dropna().astype(str).head(100)
            parsed = pd.to_datetime(sample_vals, errors="coerce", infer_datetime_format=True)
            failed = parsed.isna().sum()

            if failed > 0:
                # Check for common spelling variations
                unique_vals = self.df[col].dropna().astype(str).unique()
                variations = Counter()
                for val in unique_vals[:1000]:
                    variations[val.lower().strip()] += 1

                if len(variations) > 1:
                    issues[col] = {
                        "parse_failures": int(failed),
                        "unique_values_sample": list(unique_vals[:20]),
                        "variations": dict(variations.most_common(10))
                    }

        if issues:
            self.add_result(
                "date_consistency",
                False,
                f"Date consistency issues in {len(issues)} columns",
                {"issues": issues},
                "warning"
            )
        else:
            self.add_result(
                "date_consistency",
                True,
                "Date columns appear consistent",
                {},
                "info"
            )


class IndicLegalQAValidator(BaseValidator):
    """Validator for IndicLegalQA datasets."""

    REQUIRED_COLUMNS = ["question", "answer"]
    OPTIONAL_COLUMNS = ["context", "statutes", "precedents", "court", "date", "category", "question_id", "case_name", "judgment_date", "judgement_date", "reference_pdf"]

    def validate(self) -> DatasetAuditReport:
        """Run all validations for IndicLegalQA."""
        logger.info("validating_indiclegalqa", dataset=self.dataset_name, records=len(self.df))

        # Basic checks
        self.check_missing_values(self.REQUIRED_COLUMNS)

        # Check for question_id if it exists, otherwise use question for deduplication
        if "question_id" in self.df.columns:
            self.check_duplicates(subset=["question_id"])
        self.check_duplicates(subset=["question"])
        self.check_data_types()

        # Dataset-specific checks
        self._check_question_quality()
        self._check_answer_quality()
        self._check_context_coverage()
        self._check_legal_references()

        return self._build_report()

    def _check_question_quality(self) -> None:
        """Check question quality metrics."""
        questions = self.df["question"].dropna().astype(str)

        # Length stats
        lengths = questions.str.len()
        short_questions = (lengths < 10).sum()
        long_questions = (lengths > 500).sum()

        # Check for likely duplicate questions (fuzzy)
        # Simple approach: exact duplicates after normalization
        normalized = questions.str.lower().str.strip()
        dup_questions = normalized.duplicated(keep=False).sum()

        self.add_result(
            "question_quality",
            short_questions == 0 and long_questions == 0,
            f"Questions: {len(questions)} total, {short_questions} very short, {long_questions} very long, {dup_questions} potential duplicates",
            {
                "total": len(questions),
                "short_count": int(short_questions),
                "long_count": int(long_questions),
                "avg_length": float(lengths.mean()),
                "potential_duplicate_questions": int(dup_questions)
            },
            "warning" if (short_questions > 0 or long_questions > 0 or dup_questions > 0) else "info"
        )

    def _check_answer_quality(self) -> None:
        """Check answer quality metrics."""
        answers = self.df["answer"].dropna().astype(str)

        lengths = answers.str.len()
        short_answers = (lengths < 5).sum()
        empty_answers = (lengths == 0).sum()

        self.add_result(
            "answer_quality",
            empty_answers == 0,
            f"Answers: {len(answers)} total, {empty_answers} empty, {short_answers} very short",
            {
                "total": len(answers),
                "empty_count": int(empty_answers),
                "short_count": int(short_answers),
                "avg_length": float(lengths.mean())
            },
            "error" if empty_answers > 0 else ("warning" if short_answers > 0 else "info")
        )

    def _check_context_coverage(self) -> None:
        """Check context/evidence coverage."""
        if "context" in self.df.columns:
            has_context = self.df["context"].notna().sum()
            coverage = has_context / len(self.df) * 100

            self.add_result(
                "context_coverage",
                coverage > 50,
                f"Context coverage: {coverage:.1f}% ({has_context}/{len(self.df)})",
                {"has_context": int(has_context), "total": len(self.df), "coverage_pct": coverage},
                "warning" if coverage < 50 else "info"
            )

    def _check_legal_references(self) -> None:
        """Check for case/statute references in answers."""
        if "answer" not in self.df.columns:
            return

        answers = self.df["answer"].dropna().astype(str)

        # Look for common Indian legal citation patterns
        case_pattern = r'\b[A-Z][a-z]+ v\.? [A-Z][a-z]+\b|\b\d{4} \d+ SCC \d+\b|\bAIR \d+ \w+ \d+\b'
        statute_pattern = r'\bSection \d+[A-Z]?\b|\bArticle \d+[A-Z]?\b|\bAct,? \d{4}\b'

        import re
        has_case_ref = answers.str.contains(case_pattern, case=False, regex=True).sum()
        has_statute_ref = answers.str.contains(statute_pattern, case=False, regex=True).sum()

        self.add_result(
            "legal_references",
            True,
            f"Legal references: {has_case_ref} case citations, {has_statute_ref} statute references",
            {
                "case_citations": int(has_case_ref),
                "statute_references": int(has_statute_ref),
                "total_answers": len(answers)
            },
            "info"
        )

    def _build_report(self) -> DatasetAuditReport:
        """Build the audit report."""
        return DatasetAuditReport(
            dataset_name=self.dataset_name,
            path="",
            record_count=len(self.df),
            columns=list(self.df.columns),
            dtypes={col: str(dtype) for col, dtype in self.df.dtypes.items()},
            missing_values=self.df.isnull().sum().to_dict(),
            duplicate_count=int(self.df.duplicated().sum()),
            duplicate_examples=self.df[self.df.duplicated(keep=False)].head(5).to_dict("records"),
            validation_results=self.results,
            schema_info={},
            hash=self.compute_hash()
        )


class StatuteCandidatesValidator(BaseValidator):
    """Validator for statute candidates dataset."""

    REQUIRED_COLUMNS = ["id", "text"]
    OPTIONAL_COLUMNS = ["provision_name", "title", "year", "section_number", "chapter", "url"]

    def __init__(self, df: pd.DataFrame, dataset_name: str):
        super().__init__(df, dataset_name)

    def validate(self) -> DatasetAuditReport:
        """Run all validations for statute candidates."""
        logger.info("validating_statute_candidates", dataset=self.dataset_name, records=len(self.df))

        self.check_missing_values(self.REQUIRED_COLUMNS)
        self.check_duplicates(subset=["id"])
        self.check_data_types()

        self._check_text_quality()
        self._check_section_numbering()

        return self._build_report()

    def _check_text_quality(self) -> None:
        """Check statute text quality."""
        texts = self.df["text"].dropna().astype(str)
        lengths = texts.str.len()

        empty = (lengths == 0).sum()
        very_short = (lengths < 20).sum()

        self.add_result(
            "statute_text_quality",
            empty == 0,
            f"Statute texts: {len(texts)} total, {empty} empty, {very_short} very short",
            {"total": len(texts), "empty": int(empty), "very_short": int(very_short),
             "avg_length": float(lengths.mean())},
            "error" if empty > 0 else ("warning" if very_short > 0 else "info")
        )

    def _check_section_numbering(self) -> None:
        """Check section numbering consistency."""
        # Check for provision_name or section_number
        section_col = None
        for col in ["provision_name", "section_number"]:
            if col in self.df.columns:
                section_col = col
                break

        if section_col is None:
            return

        # Handle potential array/list values by converting to string first
        def safe_str(val):
            if isinstance(val, (list, np.ndarray)):
                return str(val)
            return str(val)

        sections = self.df[section_col].dropna().apply(safe_str)
        unique_sections = sections.nunique()

        self.add_result(
            "section_numbering",
            True,
            f"Unique {section_col} values: {unique_sections}",
            {"unique_count": int(unique_sections), "sample": sections.head(20).tolist()},
            "info"
        )

    def _build_report(self) -> DatasetAuditReport:
        return DatasetAuditReport(
            dataset_name=self.dataset_name,
            path="",
            record_count=len(self.df),
            columns=list(self.df.columns),
            dtypes={col: str(dtype) for col, dtype in self.df.dtypes.items()},
            missing_values=self.df.isnull().sum().to_dict(),
            duplicate_count=int(self.df.duplicated().sum()),
            duplicate_examples=self.df[self.df.duplicated(keep=False)].head(5).to_dict("records"),
            validation_results=self.results,
            schema_info={},
            hash=self.compute_hash()
        )


class PrecedentCandidatesValidator(BaseValidator):
    """Validator for precedent candidates dataset."""

    REQUIRED_COLUMNS = ["precedent_id", "judgment_text"]
    OPTIONAL_COLUMNS = ["case_name", "court", "date", "citation", "keywords", "summary"]

    def __init__(self, df: pd.DataFrame, dataset_name: str):
        super().__init__(df, dataset_name)

    def validate(self) -> DatasetAuditReport:
        """Run all validations for precedent candidates."""
        logger.info("validating_precedent_candidates", dataset=self.dataset_name, records=len(self.df))

        self.check_missing_values(self.REQUIRED_COLUMNS)
        self.check_duplicates(subset=["precedent_id"])
        self.check_data_types()
        self.check_date_consistency(["date"])

        self._check_judgment_quality()
        self._check_court_coverage()

        return self._build_report()

    def _check_judgment_quality(self) -> None:
        """Check judgment text quality."""
        texts = self.df["judgment_text"].dropna().astype(str)
        lengths = texts.str.len()

        empty = (lengths == 0).sum()
        very_short = (lengths < 50).sum()

        self.add_result(
            "judgment_text_quality",
            empty == 0,
            f"Judgment texts: {len(texts)} total, {empty} empty, {very_short} very short",
            {"total": len(texts), "empty": int(empty), "very_short": int(very_short),
             "avg_length": float(lengths.mean())},
            "error" if empty > 0 else ("warning" if very_short > 0 else "info")
        )

    def _check_court_coverage(self) -> None:
        """Check court coverage."""
        if "court" not in self.df.columns:
            return

        courts = self.df["court"].dropna().astype(str)
        court_counts = courts.value_counts()

        self.add_result(
            "court_coverage",
            True,
            f"Courts represented: {len(court_counts)}",
            {"court_distribution": court_counts.head(20).to_dict()},
            "info"
        )

    def _build_report(self) -> DatasetAuditReport:
        return DatasetAuditReport(
            dataset_name=self.dataset_name,
            path="",
            record_count=len(self.df),
            columns=list(self.df.columns),
            dtypes={col: str(dtype) for col, dtype in self.df.dtypes.items()},
            missing_values=self.df.isnull().sum().to_dict(),
            duplicate_count=int(self.df.duplicated().sum()),
            duplicate_examples=self.df[self.df.duplicated(keep=False)].head(5).to_dict("records"),
            validation_results=self.results,
            schema_info={},
            hash=self.compute_hash()
        )


class QueriesValidator(BaseValidator):
    """Validator for queries dataset with relevance labels."""

    REQUIRED_COLUMNS = ["id", "query_text"]
    OPTIONAL_COLUMNS = ["relevant_statutes", "relevant_precedents", "split", "difficulty", "case_title", "date", "jurisdiction", "rhetorical_roles", "relevant_statute_ids", "relevant_precedent_ids"]

    def __init__(self, df: pd.DataFrame, dataset_name: str):
        super().__init__(df, dataset_name)

    def validate(self) -> DatasetAuditReport:
        """Run all validations for queries."""
        logger.info("validating_queries", dataset=self.dataset_name, records=len(self.df))

        self.check_missing_values(self.REQUIRED_COLUMNS)
        self.check_duplicates(subset=["id"])
        self.check_data_types()

        self._check_query_quality()
        self._check_relevance_labels()
        self._check_split_distribution()

        return self._build_report()

    def _check_query_quality(self) -> None:
        """Check query text quality."""
        # Use query_text if available, otherwise check for text column
        text_col = "query_text" if "query_text" in self.df.columns else "text"
        if text_col not in self.df.columns:
            self.add_result(
                "query_quality",
                False,
                f"No text column found (expected 'query_text' or 'text')",
                {"available_columns": list(self.df.columns)},
                "error"
            )
            return

        queries = self.df[text_col].dropna().astype(str)
        lengths = queries.str.len()

        empty = (lengths == 0).sum()
        very_short = (lengths < 5).sum()

        self.add_result(
            "query_quality",
            empty == 0,
            f"Queries: {len(queries)} total, {empty} empty, {very_short} very short",
            {"total": len(queries), "empty": int(empty), "very_short": int(very_short),
             "avg_length": float(lengths.mean())},
            "error" if empty > 0 else ("warning" if very_short > 0 else "info")
        )

    def _check_relevance_labels(self) -> None:
        """Check relevance label structure."""
        for col in ["relevant_statutes", "relevant_precedents"]:
            if col not in self.df.columns:
                continue

            # Check if it's a list/array column
            sample = self.df[col].dropna().head(10)
            if len(sample) > 0:
                first_val = sample.iloc[0]
                is_list = isinstance(first_val, (list, np.ndarray))

                self.add_result(
                    f"relevance_labels_{col}",
                    is_list,
                    f"Column '{col}' {'contains lists' if is_list else 'may not contain lists'}",
                    {"sample_type": type(first_val).__name__, "non_null_count": int(self.df[col].notna().sum())},
                    "info" if is_list else "warning"
                )

    def _check_split_distribution(self) -> None:
        """Check train/val/test split distribution."""
        if "split" not in self.df.columns:
            return

        splits = self.df["split"].value_counts()

        self.add_result(
            "split_distribution",
            True,
            f"Split distribution: {splits.to_dict()}",
            {"distribution": splits.to_dict()},
            "info"
        )

    def _build_report(self) -> DatasetAuditReport:
        return DatasetAuditReport(
            dataset_name=self.dataset_name,
            path="",
            record_count=len(self.df),
            columns=list(self.df.columns),
            dtypes={col: str(dtype) for col, dtype in self.df.dtypes.items()},
            missing_values=self.df.isnull().sum().to_dict(),
            duplicate_count=int(self.df.duplicated().sum()),
            duplicate_examples=self.df[self.df.duplicated(keep=False)].head(5).to_dict("records"),
            validation_results=self.results,
            schema_info={},
            hash=self.compute_hash()
        )


def validate_dataset(df: pd.DataFrame, dataset_type: str, dataset_name: str) -> DatasetAuditReport:
    """Validate a dataset based on its type."""
    validators = {
        "indiclegalqa_original": IndicLegalQAValidator,
        "indiclegalqa_revised": IndicLegalQAValidator,
        "statute_candidates": StatuteCandidatesValidator,
        "precedent_candidates": PrecedentCandidatesValidator,
        "queries": QueriesValidator,
        "dev_queries": QueriesValidator,
    }

    validator_class = validators.get(dataset_type)
    if not validator_class:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    validator = validator_class(df, dataset_name)
    return validator.validate()