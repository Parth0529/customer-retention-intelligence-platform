"""Reusable acquisition script for the IBM Telco Customer Churn dataset.

Dataset attribution:
    Source: IBM Sample Data (telco-customer-churn-on-icp4d)
    URL:    https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
    Note:   Retrospective cross-sectional snapshot (not a prospective forecasting dataset).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_OUTPUT_PATH = Path("data/raw/Telco-Customer-Churn.csv")
EXPECTED_ROWS = 7043
EXPECTED_COLUMNS = 21

LOGGER = logging.getLogger(__name__)


def compute_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_csv_structure(
    path: Path,
    expected_rows: int = EXPECTED_ROWS,
    expected_columns: int = EXPECTED_COLUMNS,
) -> tuple[int, int, list[str]]:
    """Verify CSV row count and column count using the standard library."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Downloaded file is empty: {path}") from exc
        row_count = sum(1 for _ in reader)

    col_count = len(header)
    if row_count != expected_rows or col_count != expected_columns:
        raise ValueError(
            f"Unexpected dataset shape at {path}: got ({row_count}, {col_count}), "
            f"expected ({expected_rows}, {expected_columns})."
        )
    return row_count, col_count, header


def download_dataset(
    url: str = DATASET_URL,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download the dataset safely to ``output_path`` with atomic replacement."""
    output_path = Path(output_path)

    if output_path.exists() and not force:
        LOGGER.info(
            "File already exists at %s; skipping download (use --force to overwrite).",
            output_path,
        )
        rows, cols, _ = verify_csv_structure(output_path)
        LOGGER.info(
            "Verified existing file: %d rows x %d columns, SHA-256=%s",
            rows,
            cols,
            compute_sha256(output_path),
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")

    LOGGER.info("Downloading IBM Telco Customer Churn dataset from %s", url)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "customer-retention-intelligence-platform/0.1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} while downloading dataset.")
            payload = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP error {exc.code} downloading {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Timed out after {timeout}s downloading {url}") from exc

    if not payload:
        raise RuntimeError(f"Received empty response body from {url}")

    try:
        tmp_path.write_bytes(payload)
        rows, cols, _ = verify_csv_structure(tmp_path)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    checksum = compute_sha256(output_path)
    LOGGER.info(
        "Saved %d bytes to %s (%d rows x %d columns).",
        len(payload),
        output_path,
        rows,
        cols,
    )
    LOGGER.info("SHA-256: %s", checksum)
    LOGGER.info(
        "Attribution: IBM Sample Data (telco-customer-churn-on-icp4d). "
        "Retrospective snapshot only."
    )
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify the IBM Telco Customer Churn dataset."
    )
    parser.add_argument("--url", default=DATASET_URL, help="Source CSV URL.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV path (default: data/raw/Telco-Customer-Churn.csv).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Network timeout in seconds (default: 30).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        download_dataset(
            url=args.url,
            output_path=args.output,
            force=args.force,
            timeout=args.timeout,
        )
    except Exception as exc:
        LOGGER.error("Dataset acquisition failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
