from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import BaseHook, Param, dag, task

from batch_common import (
    business_date,
    digest,
    infer_batches,
    read,
    replace_day,
    save,
    validate_predictions,
    validate_rows,
)

MOSCOW_TZ = ZoneInfo("Europe/Moscow")

DEFAULT_ARGS = {
    "retries": 2,
    "retry_delay": timedelta(seconds=5),
    "execution_timeout": timedelta(minutes=2),
}


def _source_base_url(conn_id: str = "source_api") -> str:
    conn = BaseHook.get_connection(conn_id)
    host = (conn.host or "").rstrip("/")
    if not host:
        raise ValueError(f"Connection '{conn_id}' has empty host")
    if not host.startswith(("http://", "https://")):
        scheme = (conn.extra_dejson or {}).get("scheme", "http")
        host = f"{scheme}://{host}"
    if conn.port and f":{conn.port}" not in host.split("/", 3)[-1]:
        host = f"{host}:{conn.port}"
    return host


@dag(
    dag_id="hw_basic_batch_inference",
    start_date=datetime(2026, 9, 1, 0, 0, tzinfo=MOSCOW_TZ),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["homework", "basic"],
    params={
        "business_date": Param("2026-09-01", type="string", format="date"),
        "batch_size": Param(32, type="integer", minimum=1, maximum=1000),
    },
)
def hw_basic_batch_inference() -> None:
    @task
    def extract(**context: Any) -> dict[str, str]:
        params = context.get("params") or {}
        day = business_date(
            params.get("business_date"),
            context.get("data_interval_start"),
        )
        base_url = _source_base_url("source_api")

        with httpx.Client(timeout=10.0) as client:
            data_resp = client.get(f"{base_url}/basic/{day}.json")
            data_resp.raise_for_status()
            payload = data_resp.json()

            model_resp = client.get(f"{base_url}/models/v1.json")
            model_resp.raise_for_status()
            model_bytes = model_resp.content
            model_obj = model_resp.json()

        if payload.get("business_date") != day:
            raise ValueError(
                f"business_date mismatch: expected {day}, got {payload.get('business_date')}"
            )

        rows = payload["rows"] if isinstance(payload, dict) and "rows" in payload else payload
        return save(
            {
                "business_date": day,
                "rows": rows,
                "model": model_obj,
                "model_sha256": digest(model_bytes),
            }
        )

    @task(retries=0)
    def infer(extract_ref: dict[str, str], **context: Any) -> dict[str, str]:
        params = context.get("params") or {}
        batch_size = params.get("batch_size", 32)

        artifact = read(extract_ref)
        day = artifact["business_date"]
        checked_rows = validate_rows(artifact["rows"], day)
        predictions = infer_batches(checked_rows, artifact["model"], batch_size)
        expected_ids = [row["customer_id"] for row in checked_rows]
        validate_predictions(predictions, expected_ids)

        return save(
            {
                "business_date": day,
                "model_version": "v1",
                "predictions": predictions,
                "model_sha256": artifact["model_sha256"],
            }
        )

    @task
    def publish(infer_ref: dict[str, str]) -> dict[str, Any]:
        payload = read(infer_ref)
        day = payload["business_date"]
        model_version = payload["model_version"]
        predictions = payload["predictions"]

        conn = PostgresHook(postgres_conn_id="warehouse").get_conn()
        try:
            replace_day(conn, day, model_version, predictions)
        finally:
            conn.close()

        return {
            "business_date": day,
            "model_version": model_version,
            "rows": len(predictions),
        }

    extract_ref = extract()
    infer_ref = infer(extract_ref)
    publish(infer_ref)


dag_instance = hw_basic_batch_inference()
