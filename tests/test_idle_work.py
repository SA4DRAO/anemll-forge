"""Background priority (with a stand-in engine) and the idle worker's job handling."""
import json
import sys
import tempfile
import threading
import time
import types
import unittest
import unittest.mock
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import idle_worker as W  # noqa: E402
import qwen38_server as S  # noqa: E402


class Engine:
    """Generates one token every 20 ms until on_text says stop."""
    ctx, drafter, loop, think_forced, think_n = 1000, None, 0, 0, None
    a = types.SimpleNamespace(think=False, summary_think=False, min_p=0.0, presence=0.0, presence_nothink=0.0,
                              cors_origin="",
                              max_tokens=100)
    model = types.SimpleNamespace(pos=0)

    def __init__(self):
        self.lock, self.waiting_lock = threading.Lock(), threading.Lock()
        self.waiting, self.last_foreground = 0, 0.0

    def render(self, messages, tools, kw):
        return [1, 2, 3]

    def think_budget(self, *a):
        return 0

    def generate(self, ids, max_tokens, temp, top_p, top_k, stop, seed, on_text, *rest):
        n = 0
        while n < max_tokens:
            time.sleep(0.02)
            n += 1
            if on_text("x") is False:
                break
        return "x" * n, "stop", n, 0, n * 0.02


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(self.engine))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, out, key, **body):
        out[key] = W.get(self.url + "/v1/chat/completions", {"messages": [], **body})["choices"][0]

    def test_a_foreground_request_cuts_a_background_one(self):
        out = {}
        bg = threading.Thread(target=self.post, args=(out, "bg"), kwargs={"priority": "background", "max_tokens": 500})
        bg.start()
        time.sleep(0.2)
        t = time.time()
        self.post(out, "fg", max_tokens=5)
        bg.join()
        self.assertLess(time.time() - t, 5)
        self.assertEqual(out["bg"]["finish_reason"], "preempted")
        self.assertEqual(out["fg"]["message"]["content"], "xxxxx")
        self.assertEqual(self.engine.waiting, 0)

    def test_worker_writes_the_answer_and_keeps_a_preempted_job(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d)
            (q / "a.md").write_text("hi")
            self.assertTrue(W.run(q, q / "a.md", self.url, 3, False))
            self.assertIn("xxx", (q / "done" / "a.md").read_text())
            self.assertFalse((q / "a.md").exists())
            (q / "b.md").write_text("hi")
            cut = {"choices": [{"finish_reason": "preempted", "message": {}}]}
            with unittest.mock.patch.object(W, "get", return_value=cut):
                self.assertFalse(W.run(q, q / "b.md", self.url, 3, False))
            self.assertTrue((q / "b.md").exists())


if __name__ == "__main__":
    unittest.main()
