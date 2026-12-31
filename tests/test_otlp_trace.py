"""Tests for scripts/otlp_trace.py using a local http.server as a fake OTLP collector."""
import contextlib
import io
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import otlp_trace  # noqa: E402


class CollectorHandler(BaseHTTPRequestHandler):
    """Fake OTLP collector that records received spans."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = None
        with CollectorHandler._lock:
            CollectorHandler._bodies.append((self.path, dict(self.headers), data))
        self.send_response(CollectorHandler._statuses.pop(0) if CollectorHandler._statuses else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


CollectorHandler._lock = threading.Lock()
CollectorHandler._bodies = []
CollectorHandler._statuses = []  # scripted responses, then 200


def start_collector(port=0, statuses=()):
    CollectorHandler._bodies.clear()
    CollectorHandler._statuses[:] = statuses
    srv = ThreadingHTTPServer(("127.0.0.1", port), CollectorHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def wait_for_spans(n=1, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with CollectorHandler._lock:
            count = sum(len(data["resourceSpans"][0]["scopeSpans"][0]["spans"])
                        for _, _, data in CollectorHandler._bodies if data is not None)
        if count >= n:
            return True
        time.sleep(0.05)
    return False


class OTLPTraceTests(unittest.TestCase):
    def setUp(self):
        # Reset module-level exporter between tests
        otlp_trace._exporter = None
        self._old_endpoint = os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
        self._old_headers = os.environ.pop("OTEL_EXPORTER_OTLP_HEADERS", None)
        self._old_service = os.environ.pop("OTEL_SERVICE_NAME", None)
        self._old_content = os.environ.pop("OTEL_RECORD_CONTENT", None)

    def tearDown(self):
        if otlp_trace._exporter is not None:
            otlp_trace._exporter.stop()
            otlp_trace._exporter = None
        if self._old_endpoint is not None:
            os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = self._old_endpoint
        if self._old_headers is not None:
            os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = self._old_headers
        if self._old_service is not None:
            os.environ["OTEL_SERVICE_NAME"] = self._old_service
        if self._old_content is not None:
            os.environ["OTEL_RECORD_CONTENT"] = self._old_content

    def test_noop_without_endpoint(self):
        """No endpoint set: emit_span is a complete no-op (no thread, no error)."""
        otlp_trace.emit_span("test", {"a": 1}, 0, 1)
        otlp_trace.record_chat_completion("model", 10, 5, 0, "stop")
        # Should not raise or hang

    def test_export_to_fake_collector(self):
        """Spans are POSTed to {endpoint}/v1/traces with correct structure."""
        srv = start_collector()
        try:
            port = srv.server_address[1]
            os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{port}"
            os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = "x-api-key=test123,x-trace=abc"
            os.environ["OTEL_SERVICE_NAME"] = "forge-qwen-test"

            otlp_trace.record_chat_completion(
                model_id="qwen38-27b-ane",
                prompt_tokens=100,
                completion_tokens=50,
                cached_tokens=30,
                finish_reason="stop",
                session_id="sess-123",
                tokens_per_sec=25.5,
                spec_accept_pct=67.0,
                start_ns=1_000_000_000_000,
                end_ns=1_000_000_500_000_000,
            )

            self.assertTrue(wait_for_spans(1), "span not received by collector")

            with CollectorHandler._lock:
                bodies = list(CollectorHandler._bodies)
            self.assertGreaterEqual(len(bodies), 1)
            path, headers, data = bodies[0]

            # Path check
            self.assertEqual(path, "/v1/traces")

            # Header check
            self.assertEqual(headers.get("x-api-key"), "test123")
            self.assertEqual(headers.get("x-trace"), "abc")
            self.assertEqual(headers.get("Content-Type"), "application/json")

            # Structure check
            self.assertIn("resourceSpans", data)
            rs = data["resourceSpans"][0]
            resource_attrs = {a["key"]: a["value"]["stringValue"] for a in rs["resource"]["attributes"]}
            self.assertEqual(resource_attrs["service.name"], "forge-qwen-test")

            span = rs["scopeSpans"][0]["spans"][0]
            self.assertEqual(span["name"], "chat qwen38-27b-ane")
            self.assertEqual(span["kind"], 2)  # CLIENT
            self.assertEqual(span["startTimeUnixNano"], "1000000000000")
            self.assertEqual(span["endTimeUnixNano"], "1000000500000000")

            attrs = {a["key"]: a["value"] for a in span["attributes"]}
            self.assertEqual(attrs["gen_ai.system"]["stringValue"], "anemll")
            self.assertEqual(attrs["gen_ai.request.model"]["stringValue"], "qwen38-27b-ane")
            self.assertEqual(int(attrs["gen_ai.usage.input_tokens"]["intValue"]), 100)
            self.assertEqual(int(attrs["gen_ai.usage.output_tokens"]["intValue"]), 50)
            self.assertEqual(int(attrs["gen_ai.usage.cache_read_input_tokens"]["intValue"]), 30)
            self.assertEqual(attrs["gen_ai.response.finish_reasons"]["stringValue"], "stop")
            self.assertEqual(attrs["gen_ai.conversation.id"]["stringValue"], "sess-123")
            self.assertAlmostEqual(attrs["gen_ai.server.tokens_per_second"]["doubleValue"], 25.5)
            self.assertAlmostEqual(attrs["gen_ai.speculative_decoding.acceptance_rate"]["doubleValue"], 67.0)
        finally:
            srv.shutdown()

    def test_content_only_when_flagged(self):
        """Prompt/completion text only recorded when OTEL_RECORD_CONTENT=1."""
        srv = start_collector()
        try:
            port = srv.server_address[1]
            os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{port}"

            # Without flag
            otlp_trace.record_chat_completion(
                model_id="m", prompt_tokens=10, completion_tokens=5, cached_tokens=0,
                finish_reason="stop", content={"prompt": "hello", "completion": "world"},
            )
            self.assertTrue(wait_for_spans(1))
            with CollectorHandler._lock:
                bodies = list(CollectorHandler._bodies)
            CollectorHandler._bodies.clear()

            span = bodies[0][2]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            attrs = {a["key"] for a in span["attributes"]}
            self.assertNotIn("gen_ai.prompt", attrs)
            self.assertNotIn("gen_ai.completion", attrs)

            # With flag
            os.environ["OTEL_RECORD_CONTENT"] = "1"
            otlp_trace.record_chat_completion(
                model_id="m", prompt_tokens=10, completion_tokens=5, cached_tokens=0,
                finish_reason="stop", content={"prompt": "hello", "completion": "world"},
            )
            self.assertTrue(wait_for_spans(1))
            with CollectorHandler._lock:
                bodies = list(CollectorHandler._bodies)

            span = bodies[0][2]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            attrs = {a["key"]: a["value"] for a in span["attributes"]}
            self.assertEqual(attrs["gen_ai.prompt"]["stringValue"], "hello")
            self.assertEqual(attrs["gen_ai.completion"]["stringValue"], "world")
        finally:
            srv.shutdown()

    def test_default_service_name(self):
        """Without OTEL_SERVICE_NAME, service.name defaults to forge-qwen."""
        srv = start_collector()
        try:
            port = srv.server_address[1]
            os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{port}"

            otlp_trace.record_chat_completion(
                model_id="m", prompt_tokens=1, completion_tokens=1, cached_tokens=0,
                finish_reason="stop",
            )
            self.assertTrue(wait_for_spans(1))
            with CollectorHandler._lock:
                bodies = list(CollectorHandler._bodies)
            rs = bodies[0][2]["resourceSpans"][0]
            resource_attrs = {a["key"]: a["value"]["stringValue"] for a in rs["resource"]["attributes"]}
            self.assertEqual(resource_attrs["service.name"], "forge-qwen")
        finally:
            srv.shutdown()

    def test_drops_on_full_queue(self):
        """A full queue drops spans without blocking."""
        srv = start_collector()
        try:
            port = srv.server_address[1]
            os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{port}"

            # Create exporter with tiny queue and long flush interval so it doesn't drain
            exp = otlp_trace.OTLPExporter(
                endpoint=f"http://127.0.0.1:{port}",
                queue_size=2,
                batch_size=100,
                flush_interval=60.0,  # won't flush during test
            )
            # Fill the queue
            exp.emit_span("s", {}, 0, 1)
            exp.emit_span("s", {}, 0, 1)
            # This should drop silently (not block, not raise)
            start = time.time()
            exp.emit_span("s", {}, 0, 1)
            elapsed = time.time() - start
            self.assertLess(elapsed, 0.5, "emit_span blocked on full queue")
            exp.stop()
        finally:
            srv.shutdown()

    def test_never_raises(self):
        """record_chat_completion never raises, even with bad data."""
        try:
            otlp_trace.record_chat_completion(None, None, None, None, None)
        except Exception:
            self.fail("record_chat_completion raised")


class RetryTests(unittest.TestCase):
    def exporter(self, port, **kw):
        kw = {"flush_interval": 0.1, "retry_base": 0.02, "retry_max": 0.05, **kw}
        exp = otlp_trace.OTLPExporter(endpoint=f"http://127.0.0.1:{port}", **kw)
        self.addCleanup(exp.stop)
        return exp

    def collector(self, port=0, statuses=()):
        srv = start_collector(port, statuses)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def names(self):
        with CollectorHandler._lock:
            return [s["name"] for _, _, d in CollectorHandler._bodies
                    for s in d["resourceSpans"][0]["scopeSpans"][0]["spans"]]

    def wait(self, cond, timeout=5.0):
        deadline = time.time() + timeout
        while not cond() and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(cond())

    def test_collector_down_then_recovers(self):
        """Every span emitted during an outage arrives once, in order, after it ends."""
        srv = start_collector()
        port = srv.server_address[1]
        srv.shutdown()
        srv.server_close()
        exp = self.exporter(port, batch_size=4)
        start = time.time()
        for i in range(15):
            exp.emit_span(f"s{i}", {}, 0, 1)
        self.assertLess(time.time() - start, 0.5, "emit_span blocked during outage")
        time.sleep(0.3)  # several failed attempts
        self.collector(port)
        self.wait(lambda: len(self.names()) >= 15)
        self.assertEqual(self.names(), [f"s{i}" for i in range(15)])
        self.assertEqual(exp.dropped, 0)

    def test_retries_429_and_5xx_with_same_span_id(self):
        srv = self.collector(statuses=[429, 503])
        exp = self.exporter(srv.server_address[1])
        exp.emit_span("s", {}, 0, 1)
        self.wait(lambda: len(self.names()) >= 3)
        with CollectorHandler._lock:
            ids = {d["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["spanId"]
                   for _, _, d in CollectorHandler._bodies}
        self.assertEqual(len(ids), 1)
        self.assertEqual(exp.dropped, 0)

    def test_other_4xx_is_dropped_without_retry(self):
        srv = self.collector(statuses=[401])
        exp = self.exporter(srv.server_address[1])
        exp.emit_span("bad", {}, 0, 1)
        self.wait(lambda: exp.dropped == 1)
        exp.emit_span("good", {}, 0, 1)
        self.wait(lambda: len(self.names()) >= 2)
        self.assertEqual(self.names(), ["bad", "good"])

    def test_long_outage_is_bounded_counted_and_logged(self):
        srv = self.collector(statuses=[503] * 10000)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exp = self.exporter(srv.server_address[1], queue_size=5, batch_size=1)
            exp.emit_span("s", {}, 0, 1)
            self.wait(lambda: self.names())  # worker now holds this one
            for _ in range(20):
                exp.emit_span("s", {}, 0, 1)
            self.assertEqual(exp._queue.qsize(), 5)
            self.assertEqual(exp.dropped, 15)
            exp._last_log = 0.0  # a minute passes
            self.wait(lambda: "dropped 15 spans" in out.getvalue())

    def test_gives_up_after_retry_window(self):
        srv = self.collector(statuses=[503] * 10000)
        exp = self.exporter(srv.server_address[1], retry_for=0.1)
        exp.emit_span("s", {}, 0, 1)
        self.wait(lambda: exp.dropped == 1)


if __name__ == "__main__":
    unittest.main()
