"""Tiny OpenTelemetry OTLP/JSON exporter for local Qwen sessions.

Stdlib only. If OTEL_EXPORTER_OTLP_ENDPOINT is unset this is a complete no-op.
A bounded queue and one background daemon thread POST batches to
{endpoint}/v1/traces with headers from OTEL_EXPORTER_OTLP_HEADERS
(comma-separated k=v). Never blocks or raises into request handling.

Connection errors, 429 and 5xx are retried with backoff, for up to an hour per
batch; new spans wait in the queue meanwhile. A full queue, any other 4xx or an
expired retry drops spans, and the running total is logged. Spans still unsent
when the process exits are lost.

Delivery is at least once: if a response is lost after the collector stored the
batch, the retry sends it again. Span ids are fixed when the span is created, so
count distinct SpanId where duplicates matter.
"""
import json
import os
import queue
import threading
import time
import uuid
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlparse


def _env(name):
    return os.environ.get(name, "")


class OTLPExporter:
    """Background OTLP/JSON span exporter."""

    def __init__(self, endpoint=None, headers=None, service_name="forge-qwen",
                 queue_size=1024, batch_size=32, flush_interval=5.0, timeout=5.0,
                 retry_base=1.0, retry_max=60.0, retry_for=3600.0):
        self.endpoint = (endpoint or "").rstrip("/")
        if not self.endpoint:
            self._enabled = False
            self._thread = None
            return
        self._enabled = True
        self.service_name = service_name or "forge-qwen"
        self.queue_size = max(1, int(queue_size))
        self.batch_size = max(1, int(batch_size))
        self.flush_interval = max(0.1, float(flush_interval))
        self.timeout = max(0.1, float(timeout))
        self._queue = queue.Queue(maxsize=self.queue_size)
        self._headers = self._parse_headers(headers or "")
        self.retry_base = max(0.01, float(retry_base))
        self.retry_max = max(self.retry_base, float(retry_max))
        self.retry_for = float(retry_for)
        self.dropped = 0
        self._dropped_logged = 0
        self._drop_lock = threading.Lock()
        self._last_log = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="otlp-exporter", daemon=True)
        self._thread.start()

    @staticmethod
    def _parse_headers(s):
        out = {}
        for part in s.split(","):
            part = part.strip()
            if "=" in part:
                k, v = part.split("=", 1)
                k = k.strip()
                if k:
                    out[k] = v.strip()
        return out

    def _log(self, msg, force=False):
        """Print at most one line a minute unless forced. True if printed."""
        now = time.time()
        if not force and now - self._last_log < 60.0:
            return False
        self._last_log = now
        try:
            print(f"[otlp] {msg}", flush=True)
        except Exception:  # noqa: BLE001
            pass
        return True

    def _drop(self, n):
        with self._drop_lock:
            self.dropped += n

    def _report_drops(self):
        """Worker thread only, so request threads never print."""
        total = self.dropped
        if total != self._dropped_logged and self._log(f"dropped {total} spans since start"):
            self._dropped_logged = total

    def emit_span(self, name, attributes, start_ns, end_ns, kind=2):
        """Enqueue one span. Never blocks or raises."""
        if not self._enabled:
            return
        try:
            span = {
                "traceId": uuid.uuid4().hex,
                "spanId": uuid.uuid4().hex[:16],
                "name": name,
                "kind": kind,
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": [_attr(k, v) for k, v in attributes.items() if v is not None],
            }
            self._queue.put_nowait(span)
        except Exception:  # noqa: BLE001  full queue or anything else: drop and count
            self._drop(1)

    def _run(self):
        while not self._stop.is_set():
            self._report_drops()
            try:
                spans = [self._queue.get(timeout=self.flush_interval)]
            except queue.Empty:
                continue
            while len(spans) < self.batch_size:
                try:
                    spans.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                sent = self._flush(spans)
            except Exception as e:  # noqa: BLE001  a bug or bad config: keep the worker alive
                self._log(f"export failed: {type(e).__name__}")
                sent = False
            if not sent:
                self._drop(len(spans))

    def _flush(self, spans):
        """Send one batch, retrying while the failure looks temporary. True if delivered."""
        body = json.dumps({
            "resourceSpans": [{
                "resource": {"attributes": [
                    {"key": "service.name", "value": {"stringValue": self.service_name}},
                ]},
                "scopeSpans": [{
                    "scope": {"name": self.service_name},
                    "spans": spans,
                }],
            }]
        }).encode()
        started = time.monotonic()
        delay = self.retry_base
        failures = 0
        while True:
            try:
                status = self._post(body)
                error = f"collector returned {status}"
                retry = status == 429 or status >= 500
            except (OSError, HTTPException) as e:
                status, error, retry = None, f"export failed: {type(e).__name__}", True
            if status is not None and status < 400:
                if failures:
                    self._log(f"export recovered after {failures} failed attempts", force=True)
                return True
            failures += 1
            if not retry or time.monotonic() - started >= self.retry_for:
                self._log(f"{error}, giving up on {len(spans)} spans")
                return False
            self._report_drops()  # first: the drop count matters more than the retry line
            self._log(f"{error}, retrying")
            if self._stop.wait(delay):
                return False
            delay = min(delay * 2, self.retry_max)

    def _post(self, body):
        parsed = urlparse(self.endpoint)
        cls = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        conn = cls(parsed.hostname, parsed.port, timeout=self.timeout)
        try:
            conn.request("POST", parsed.path.rstrip("/") + "/v1/traces", body=body,
                         headers={**self._headers, "Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            return resp.status
        finally:
            conn.close()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            try:
                self._thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass


def _attr(key, value):
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


# Module-level singleton so the server can call otlp_trace.emit(...) without wiring.
_exporter = None
_lock = threading.Lock()


def _get_exporter():
    global _exporter
    if _exporter is None:
        with _lock:
            if _exporter is None:
                endpoint = _env("OTEL_EXPORTER_OTLP_ENDPOINT")
                headers = _env("OTEL_EXPORTER_OTLP_HEADERS")
                service = _env("OTEL_SERVICE_NAME") or "forge-qwen"
                _exporter = OTLPExporter(endpoint=endpoint, headers=headers, service_name=service)
    return _exporter


def emit_span(name, attributes, start_ns, end_ns, kind=2):
    """Emit one span through the module-level exporter. No-op if no endpoint."""
    try:
        _get_exporter().emit_span(name, attributes, start_ns, end_ns, kind)
    except Exception:  # noqa: BLE001
        pass


def record_chat_completion(model_id, prompt_tokens, completion_tokens, cached_tokens,
                           finish_reason, session_id=None, ttft_s=None, tokens_per_sec=None,
                           spec_accept_pct=None, content=None, start_ns=None, end_ns=None):
    """Convenience helper for chat completions."""
    now_ns = time.time_ns()
    start_ns = start_ns or now_ns
    end_ns = end_ns or now_ns
    attrs = {
        "gen_ai.system": "anemll",
        "gen_ai.request.model": model_id,
        "gen_ai.usage.input_tokens": prompt_tokens,
        "gen_ai.usage.output_tokens": completion_tokens,
        "gen_ai.usage.cache_read_input_tokens": cached_tokens,
        "gen_ai.response.finish_reasons": finish_reason,
    }
    if ttft_s is not None:
        attrs["gen_ai.server.time_to_first_token"] = ttft_s
    if tokens_per_sec is not None:
        attrs["gen_ai.server.tokens_per_second"] = tokens_per_sec
    if spec_accept_pct is not None:
        attrs["gen_ai.speculative_decoding.acceptance_rate"] = spec_accept_pct
    if session_id:
        attrs["gen_ai.conversation.id"] = session_id
    if content is not None and _env("OTEL_RECORD_CONTENT") == "1":
        attrs["gen_ai.prompt"] = content.get("prompt", "")
        attrs["gen_ai.completion"] = content.get("completion", "")
    emit_span("chat qwen38-27b-ane", attrs, start_ns, end_ns, kind=2)
