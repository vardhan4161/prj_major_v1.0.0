#!/usr/bin/env python
"""
Dataset audit script for Indian Legal Agentic RAG.

Loads all datasets, runs validation, compares original vs revised,
and saves audit reports and manifests.
"""

import sys
from pathlib import Path
import json

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.data.loaders import (
    DatasetLoader,
    load_indiclegalqa_original,
    load_indiclegalqa_revised,
    load_statute_candidates,
)
from indian_legal_rag.data.validators import (
    validate_dataset,
    DatasetAuditReport,
)
from indian_legal_rag.data.manifests import ManifestManager, ProcessingStage

logger = get_logger(__name__)


def load_dev_queries(path: Path):
    """Load dev queries dataset."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path, format="parquet")
    logger.info("loaded_dev_queries", path=str(path), records=len(df))
    return df


def compare_indiclegalqa_datasets(original_df, revised_df) -> dict:
    """Compare original and revised IndicLegalQA datasets."""
    comparison = {
        "original_records": len(original_df),
        "revised_records": len(revised_df),
        "record_count_match": len(original_df) == len(revised_df),
        "column_differences": {},
        "field_spelling_differences": {},
        "content_differences": 0,
        "sample_differences": [],
    }

    # Compare columns
    orig_cols = set(original_df.columns)
    rev_cols = set(revised_df.columns)
    comparison["column_differences"] = {
        "only_in_original": list(orig_cols - rev_cols),
        "only_in_revised": list(rev_cols - orig_cols),
        "common": list(orig_cols & rev_cols),
    }

    # Check for spelling differences in common columns
    common_cols = orig_cols & rev_cols
    for col in common_cols:
        if col.lower() in ["judgment_date", "judgement_date"]:
            # Check the actual column names
            orig_has = "judgment_date" in orig_cols
            rev_has = "judgement_date" in rev_cols
            if orig_has != rev_has:
                comparison["field_spelling_differences"][col] = {
                    "original_column": "judgment_date" if orig_has else "judgement_date",
                    "revised_column": "judgement_date" if rev_has else "judgment_date",
                }

    # Compare content for common records (by question_id if available)
    if "question_id" in common_cols:
        orig_indexed = original_df.set_index("question_id")
        rev_indexed = revised_df.set_index("question_id")
        common_ids = set(orig_indexed.index) & set(rev_indexed.index)

        diff_count = 0
        for qid in list(common_ids)[:100]:  # Sample first 100
            orig_row = orig_indexed.loc[qid]
            rev_row = rev_indexed.loc[qid]
            for col in common_cols:
                if col != "question_id":
                    orig_val = str(orig_row[col]) if col in orig_row else ""
                    rev_val = str(rev_row[col]) if col in rev_row else ""
                    if orig_val != rev_val:
                        diff_count += 1
                        if len(comparison["sample_differences"]) < 10:
                            comparison["sample_differences"].append({
                                "question_id": qid,
                                "field": col,
                                "original": orig_val[:200],
                                "revised": rev_val[:200],
                            })
        comparison["content_differences"] = diff_count

    return comparison


def save_audit_report(reports: dict, output_dir: Path) -> Path:
    """Save audit report to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "dataset_audit_report.json"

    # Convert reports to serializable format
    serializable = {}
    for name, report in reports.items():
        if isinstance(report, DatasetAuditReport):
            serializable[name] = {
                "dataset_name": report.dataset_name,
                "path": report.path,
                "record_count": report.record_count,
                "columns": report.columns,
                "dtypes": report.dtypes,
                "missing_values": report.missing_values,
                "duplicate_count": report.duplicate_count,
                "duplicate_examples": report.duplicate_examples[:5],
                "validation_results": [
                    {
                        "check_name": r.check_name,
                        "passed": r.passed,
                        "message": r.message,
                        "details": r.details,
                        "severity": r.severity,
                    }
                    for r in report.validation_results
                ],
                "schema_info": report.schema_info,
                "hash": report.hash,
            }
        else:
            serializable[name] = report

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, default=str)

    logger.info("audit_report_saved", path=str(report_path))
    return report_path


def save_comparison_report(comparison: dict, output_dir: Path) -> Path:
    """Save comparison report to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "indiclegalqa_comparison_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, default=str)

    logger.info("comparison_report_saved", path=str(report_path))
    return report_path


def main():
    """Run dataset audit."""
    # Configure logging
    configure_logging(log_level="INFO", log_format="console")

    # Get settings
    settings = get_settings()

    logger.info("starting_dataset_audit", project_root=str(settings.paths.raw_data_dir.parent.parent))

    # Initialize manifest manager
    manifest_manager = ManifestManager(settings.paths.manifest_dir)

    # Track all audit reports
    audit_reports = {}

    # Dataset configurations from settings
    datasets_config = settings.data.datasets

    loader = DatasetLoader()

    for dataset_config in datasets_config:
        name = dataset_config.name
        path = Path(dataset_config.path)
        format = dataset_config.format

        logger.info("auditing_dataset", name=name, path=str(path))

        if not path.exists():
            logger.warning("dataset_not_found", name=name, path=str(path))
            audit_reports[name] = {
                "error": f"File not found: {path}",
                "status": "MISSING",
            }
            continue

        try:
            # Load dataset
            if format == "json":
                if "original" in name:
                    df = load_indiclegalqa_original(path)
                elif "revised" in name:
                    df = load_indiclegalqa_revised(path)
                else:
                    df = loader.load_dataframe(path, format)
            elif format == "parquet":
                if "statute" in name:
                    df = load_statute_candidates(path)
                elif "dev_queries" in name or "queries" in name:
                    df = load_dev_queries(path)
                else:
                    df = loader.load_dataframe(path, format)
            else:
                df = loader.load_dataframe(path, format)

            logger.info("dataset_loaded", name=name, records=len(df), columns=list(df.columns))

            # Run validation
            audit_report = validate_dataset(df, name, name)
            audit_report.path = str(path)
            audit_reports[name] = audit_report

            # Create and save manifest for raw stage
            manifest = manifest_manager.create_dataset_manifest(
                name=name,
                source_path=path,
                df=df,
                stage=ProcessingStage.RAW,
            )
            manifest_manager.save_dataset_manifest(manifest)
            logger.info("manifest_saved", name=name, stage="raw", hash=manifest.hash)

        except Exception as e:
            logger.error("audit_failed", name=name, error=str(e), exc_info=True)
            audit_reports[name] = {
                "error": str(e),
                "status": "FAILED",
            }

    # Compare original vs revised IndicLegalQA
    if "indiclegalqa_original" in audit_reports and "indiclegalqa_revised" in audit_reports:
        orig_report = audit_reports["indiclegalqa_original"]
        rev_report = audit_reports["indiclegalqa_revised"]

        if isinstance(orig_report, DatasetAuditReport) and isinstance(rev_report, DatasetAuditReport):
            # Need to reload dataframes for comparison
            orig_df = load_indiclegalqa_original(Path("data/raw/IndicLegalQA Dataset_10K.json"))
            rev_df = load_indiclegalqa_revised(Path("data/raw/IndicLegalQA Dataset_10K_Revised.json"))
            comparison = compare_indiclegalqa_datasets(orig_df, rev_df)
            audit_reports["indiclegalqa_comparison"] = comparison
            save_comparison_report(comparison, settings.paths.output_dir / "audit")

    # Save audit report
    save_audit_report(audit_reports, settings.paths.output_dir / "audit")

    # Print summary
    print("\n" + "=" * 60)
    print("DATASET AUDIT SUMMARY")
    print("=" * 60)

    for name, report in audit_reports.items():
        if name == "indiclegalqa_comparison":
            print(f"\n{name}:")
            print(f"  Original records: {report['original_records']}")
            print(f"  Revised records: {report['revised_records']}")
            print(f"  Record count match: {report['record_count_match']}")
            print(f"  Content differences (sample): {report['content_differences']}")
            print(f"  Column differences: {report['column_differences']}")
            print(f"  Field spelling differences: {report['field_spelling_differences']}")
        elif isinstance(report, DatasetAuditReport):
            print(f"\n{name}:")
            print(f"  Records: {report.record_count}")
            print(f"  Columns: {len(report.columns)}")
            print(f"  Duplicates: {report.duplicate_count}")
            print(f"  Missing values: {sum(report.missing_values.values())}")
            validation_passed = sum(1 for r in report.validation_results if r.passed)
            validation_total = len(report.validation_results)
            print(f"  Validations passed: {validation_passed}/{validation_total}")
            for vr in report.validation_results:
                if not vr.passed and vr.severity in ["warning", "error"]:
                    print(f"    [{vr.severity.upper()}] {vr.check_name}: {vr.message}")
        elif isinstance(report, dict) and report.get("status") in ["MISSING", "FAILED"]:
            print(f"\n{name}: {report['status']} - {report['error']}")

    print("\n" + "=" * 60)
    print(f"Reports saved to: {settings.paths.output_dir / 'audit'}")
    print("=" * 60)


if __name__ == "__main__":
    main()