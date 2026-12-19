"""Thin HTTP client for the MRE serving API, Prometheus text parsing, and
optional Prometheus time-series queries."""

import os
import time

import requests
from prometheus_client.parser import text_string_to_metric_families


API_BASE_URL = os.environ.get("MRE_API_URL", "http://localhost:8000")
PROMETHEUS_URL = os.environ.get("MRE_PROMETHEUS_URL", "http://localhost:9090")


class ApiError(Exception):
    """Raised when the API is unreachable or returns an error status."""


def _request(method, path, payload=None, timeout=5, raise_on_error=True):
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(method, url, json=payload, timeout=timeout)
        if raise_on_error:
            resp.raise_for_status()
        return resp
    except requests.RequestException as exc:
        raise ApiError(f"{method} {path}: {exc}") from exc


def health():
    """GET /health -> {status, service}."""
    return _request("GET", "/health").json()


def ready():
    """GET /ready -> (body, status_code); 503 when not ready."""
    resp = _request("GET", "/ready", raise_on_error=False)
    return resp.json(), resp.status_code


def predict(payload):
    """POST /predict -> PredictionResponse dict."""
    return _request("POST", "/predict", payload=payload, timeout=10).json()


def metrics():
    """GET /metrics -> {metric_name: [(sample_name, labels, value), ...]}."""
    resp = _request("GET", "/metrics")
    out = {}
    for family in text_string_to_metric_families(resp.text):
        out[family.name] = [
            (sample.name, sample.labels, sample.value)
            for sample in family.samples
        ]
    return out


def counter_sum(m, name):
    """Sum a plain Counter family (skips _sum/_count/_bucket/_created)."""
    return int(sum(v for n, _, v in m.get(name, []) if "_" not in n))


def gauge_map(m, name, label="model_name"):
    """Return {label_value: value} for a Gauge family."""
    return {
        labels.get(label, "?"): v
        for n, labels, v in m.get(name, [])
        if not n.endswith("_created")
    }


def histogram_stats(m, name, label="model_name"):
    """Return {label_value: {"count": int, "sum": float, "avg": float}}."""
    out = {}
    for sname, labels, v in m.get(name, []):
        key = labels.get(label, "?")
        if sname.endswith("_count"):
            out.setdefault(key, {})["count"] = int(v)
        elif sname.endswith("_sum"):
            out.setdefault(key, {})["sum"] = float(v)
    for key, stats in out.items():
        count = stats.get("count", 0)
        stats["avg"] = (stats.get("sum", 0.0) / count) if count else 0.0
    return out


def prometheus_query_range(query, minutes=60, step="60s"):
    """Prometheus /api/v1/query_range -> [(metric_labels, [(ts, value), ...])]."""
    end = time.time()
    start = end - minutes * 60
    try:
        resp = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={"query": query, "start": start, "end": end, "step": step},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise ApiError(f"Prometheus query failed: {exc}") from exc

    if data.get("status") != "success":
        raise ApiError(f"Prometheus query error: {data.get('error')}")

    return [
        (result["metric"], [(float(ts), float(val)) for ts, val in result["values"]])
        for result in data["data"]["result"]
    ]
