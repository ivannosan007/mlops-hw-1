import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_30d"]
LIMITS = [(18, 100), (0, 240), (0, 10000), (0, 100)]
ARTIFACTS = Path(os.environ.get("BATCH_ARTIFACTS", "/opt/airflow/include/artifacts"))

logger = logging.getLogger(__name__)


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save(value):
    content = canonical(value)
    sha = digest(content)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARTIFACTS, delete=False) as file:
        file.write(content)
        temporary = Path(file.name)
    temporary.replace(ARTIFACTS / f"{sha}.json")
    return {"sha256": sha}


def read(ref):
    sha = ref["sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Invalid artifact reference")
    content = (ARTIFACTS / f"{sha}.json").read_bytes()
    if digest(content) != sha:
        raise ValueError("Artifact checksum mismatch")
    return json.loads(content)


def business_date(explicit, interval_start):
    if explicit:
        return date.fromisoformat(explicit).isoformat()
    if interval_start is None:
        raise ValueError("business_date is required without a data interval")
    return interval_start.in_timezone("Europe/Moscow").to_date_string()


def _is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_rows(rows, day):
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError("rows must be a non-empty list")

    seen_ids = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict")

        customer_id = row["customer_id"]
        if not isinstance(customer_id, str) or not customer_id.strip():
            raise ValueError(f"Invalid customer_id at row {idx}")
        if customer_id in seen_ids:
            raise ValueError(f"Duplicate customer_id: {customer_id}")
        seen_ids.add(customer_id)

        if row["business_date"] != day:
            raise ValueError(
                f"business_date mismatch for {customer_id}: expected {day}, got {row['business_date']}"
            )

        for feat, (low, high) in zip(FEATURES, LIMITS):
            val = row[feat]
            if not _is_finite_number(val):
                raise ValueError(f"Invalid {feat} for {customer_id}: {val!r}")
            fval = float(val)
            if not (low <= fval <= high):
                raise ValueError(
                    f"Feature {feat}={fval} out of range [{low}, {high}] for {customer_id}"
                )

    return rows


def validate_model(model):
    if model["feature_names"] != FEATURES:
        raise ValueError("Feature order mismatch")
    for field in ("mean", "scale", "weights"):
        if len(model[field]) != len(FEATURES):
            raise ValueError("Model dimensions mismatch")
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in model[field]
        ):
            raise ValueError("Invalid model coefficient")
    if (
        any(v <= 0 for v in model["scale"])
        or type(model["bias"]) not in (int, float)
        or not math.isfinite(model["bias"])
    ):
        raise ValueError("Invalid model scale or bias")


def predict(rows, model):
    validate_model(model)
    matrix = np.asarray(
        [[row[name] for name in FEATURES] for row in rows], dtype=np.float64
    )
    normalized = (matrix - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = normalized @ np.asarray(model["weights"]) + model["bias"]
    scores = np.round(1 / (1 + np.exp(-np.clip(logits, -700, 700))), 8)
    return [
        {
            "customer_id": row["customer_id"],
            "score": float(score),
            "label": int(score >= 0.5),
        }
        for row, score in zip(rows, scores)
    ]


def infer_batches(rows, model, batch_size):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError(f"batch_size must be an int, got {batch_size!r}")
    if not (1 <= batch_size <= 1000):
        raise ValueError(f"batch_size out of range [1, 1000]: {batch_size}")

    predictions = []
    total = len(rows)
    for batch_num, start in enumerate(range(0, total, batch_size), start=1):
        batch = rows[start : start + batch_size]
        logger.info("Batch %d size=%d", batch_num, len(batch))
        predictions.extend(predict(batch, model))
    return predictions


def validate_predictions(predictions, expected_ids):
    if not isinstance(predictions, list):
        raise ValueError("predictions must be a list")

    expected_list = list(expected_ids)
    expected_set = set(expected_list)
    if len(expected_set) != len(expected_list):
        raise ValueError("expected_ids must not contain duplicates")

    if len(predictions) != len(expected_list):
        raise ValueError(
            f"Predictions count mismatch: expected {len(expected_list)}, got {len(predictions)}"
        )

    seen_ids = set()
    for idx, pred in enumerate(predictions):
        if not isinstance(pred, dict):
            raise ValueError(f"Prediction {idx} must be a dict")

        cid = pred["customer_id"]
        if not isinstance(cid, str) or cid not in expected_set:
            raise ValueError(f"Unexpected customer_id: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate customer_id in predictions: {cid}")
        seen_ids.add(cid)

        score = pred["score"]
        if not _is_finite_number(score):
            raise ValueError(f"Invalid score for {cid}: {score!r}")
        fscore = float(score)
        if not (0.0 <= fscore <= 1.0):
            raise ValueError(f"score out of [0, 1] for {cid}: {fscore}")

        label = pred["label"]
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise ValueError(f"Invalid label for {cid}: {label!r}")
        if label != int(fscore >= 0.5):
            raise ValueError(f"Label mismatch for {cid}: score={fscore}, label={label}")

    if seen_ids != expected_set:
        raise ValueError("Predictions customer_id set mismatch")


def replace_day(conn, day, model_version, predictions):
    if not predictions:
        raise ValueError("Empty predictions")

    lock_key = f"{day}:{model_version}"
    rows = [
        (
            day,
            model_version,
            pred["customer_id"],
            pred["score"],
            pred["label"],
        )
        for pred in predictions
    ]

    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (lock_key,),
            )
            cur.execute(
                """
                DELETE FROM predictions
                WHERE business_date = %s AND model_version = %s
                """,
                (day, model_version),
            )
            cur.executemany(
                """
                INSERT INTO predictions (
                    business_date,
                    model_version,
                    customer_id,
                    score,
                    label
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                rows,
            )
