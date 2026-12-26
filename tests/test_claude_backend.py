"""Offline tests for the Claude backend. No model or network calls."""

import base64
import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from google.genai import types

from utils import claude_utils, gemini_utils, scholar_utils
from utils.paper_banana_utils import execute_plot_code_worker


def _png(size):
    return cv2.imencode(".png", np.zeros((size, size, 3), np.uint8))[1].tobytes()


@pytest.fixture
def run_dir(tmp_path):
    claude_utils.start_run(str(tmp_path))
    yield tmp_path
    claude_utils._cache.__init__()


def test_model_routing():
    assert claude_utils.is_claude_model("claude-opus-5-6")
    assert claude_utils.is_claude_model("opus")
    assert not claude_utils.is_claude_model("gemini-3.1-pro-preview")
    assert not claude_utils.is_claude_model("gpt-5")


def test_contents_conversion():
    blocks = claude_utils.contents_to_blocks(
        [
            "plain",
            types.Part.from_text(text="part"),
            types.Part.from_bytes(data=b"%PDF-1", mime_type="application/pdf"),
            types.Part.from_bytes(data=_png(3000), mime_type="image/png"),
        ]
    )
    assert [b["type"] for b in blocks] == ["text", "text", "document", "image"]
    assert base64.b64decode(blocks[2]["source"]["data"]) == b"%PDF-1"
    raw = np.frombuffer(base64.b64decode(blocks[3]["source"]["data"]), np.uint8)
    assert max(cv2.imdecode(raw, 1).shape) == 2000


def test_long_answer_in_parts_is_joined():
    events = [
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "ab"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "cd"}]}},
        {"type": "result", "result": "cd"},
    ]
    out = "\n".join(json.dumps(e) for e in events)
    assert claude_utils.parse_stream(out, uses_tools=False)[0] == "abcd"
    assert claude_utils.parse_stream(out, uses_tools=True)[0] == "cd"


def test_cache_resumes_and_keeps_repeats_independent(run_dir, monkeypatch):
    answers = iter(['{"n": 1}', '{"n": 2}'])
    monkeypatch.setattr(gemini_utils, "call_claude", lambda r: next(answers))

    def ask():
        return gemini_utils.call_gemini_with_text_prompt("same", "opus")[
            "parsed_response"
        ]["n"]

    assert [ask(), ask()] == [1, 2]
    claude_utils.start_run(str(run_dir))  # rerun: no answers are left to give
    assert [ask(), ask()] == [1, 2]


def test_unparseable_answer_is_retried_not_cached(run_dir, monkeypatch):
    answers = iter(["not json", '{"n": 1}'])
    monkeypatch.setattr(gemini_utils, "call_claude", lambda r: next(answers))
    out = gemini_utils.call_gemini_with_text_prompt("x", "opus", base_interval_sec=0)
    assert out["parsed_response"] == {"n": 1}
    assert len(os.listdir(run_dir / "llm_cache")) == 1


@pytest.mark.parametrize(
    "message,error",
    [
        ("You've hit your limit · resets 3pm", claude_utils.ClaudeUnavailableError),
        ("Not logged in · Please run /login", claude_utils.ClaudeUnavailableError),
        ("API Error: 529 overloaded", RuntimeError),
    ],
)
def test_cli_errors(message, error, monkeypatch):
    class Proc:
        returncode, stderr = 1, ""
        stdout = json.dumps({"type": "result", "is_error": True, "result": message})

    monkeypatch.setattr(claude_utils.subprocess, "run", lambda *a, **k: Proc)
    with pytest.raises(error):
        claude_utils.call_claude(claude_utils.build_request(["hi"], "opus", {}))


def test_plot_runs_isolated(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    code = (
        "```python\nimport os\nimport matplotlib.pyplot as plt\n"
        "assert 'GEMINI_API_KEY' not in os.environ\nplt.plot([1, 2])\n```"
    )
    assert base64.b64decode(execute_plot_code_worker(code))[:2] == b"\xff\xd8"
    assert execute_plot_code_worker("raise SystemExit(3)") is None


def test_plot_that_closes_its_own_figure_is_kept():
    code = (
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\n"
        "ax.plot([1, 2])\nfig.savefig('mine.png')\nplt.close(fig)"
    )
    assert base64.b64decode(execute_plot_code_worker(code))[:2] == b"\xff\xd8"


def test_tikz_renders_and_reports_errors():
    good = r"\documentclass[tikz]{standalone}\begin{document}\tikz\draw(0,0)--(1,1);\end{document}"
    image, error = claude_utils.render_tikz(good)
    assert image[:2] == b"\xff\xd8" and not error
    image, error = claude_utils.render_tikz(good.replace(r"\draw", r"\nope"))
    assert image is None and "Undefined control sequence" in error


def _record(title, abstract="text", year=2020, cites=0):
    return {
        "title": title,
        "abstract": abstract,
        "year": year,
        "publicationDate": f"{year}-05-01",
        "citationCount": cites,
    }


def test_lookup_falls_through_failed_and_empty_sources(monkeypatch):
    def down(title):
        raise scholar_utils.LookupFailed("429")

    monkeypatch.setattr(scholar_utils, "S2_API_KEY", None)
    monkeypatch.setattr(
        scholar_utils, "_search_openalex", lambda t: [_record(t, abstract="")]
    )
    monkeypatch.setattr(scholar_utils, "_search_arxiv", lambda t: [_record(t)])
    monkeypatch.setattr(scholar_utils, "_search_s2", down)
    assert scholar_utils.s2_title_search("A Paper")["abstract"] == "text"
    monkeypatch.setattr(scholar_utils, "_search_arxiv", down)
    assert scholar_utils.s2_title_search("A Paper") is None

    # An unconfirmed title is not looked up again.
    monkeypatch.setattr(scholar_utils, "_search_arxiv", lambda t: [_record(t)])
    assert scholar_utils.s2_title_search("A Paper") is None


@pytest.mark.parametrize(
    "a,b,same",
    [
        ("BERT: Pre-training of Deep Models", "BERT: Pretraining of deep models", True),
        ("Generative Adversarial Nets", "Generative Adversarial Net", True),
        ("Segment Anything in Images and Videos", "Segment Anything", False),
        ("A Survey of GPT-3 and Its Uses in Law", "A Survey of GPT-4 and Its Uses in Law", False),
    ],
)  # fmt: skip
def test_same_title(a, b, same):
    assert scholar_utils._same_title(a, b) is same


def test_account_email_never_reaches_the_paper(monkeypatch):
    class Proc:
        returncode, stderr = 0, ""
        stdout = json.dumps({"type": "result", "result": "by Me@Example.org"}) + (
            "\n" + json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "by Me@Example.org"}]}})
        )  # fmt: skip

    monkeypatch.setattr(claude_utils, "account_email", lambda: "me@example.org")
    monkeypatch.setattr(claude_utils.subprocess, "run", lambda *a, **k: Proc)
    with pytest.raises(ValueError, match="email"):
        claude_utils.call_claude(claude_utils.build_request(["hi"], "opus", {}))


def test_match_is_strict_and_respects_cutoff():
    def match(records, cutoff=None):
        return scholar_utils._best_match(
            records, "Deep Residual Learning for Image Recognition", 2016, cutoff
        )

    exact = _record("Deep residual learning for image recognition", cites=9)
    near = _record("Deep Residual Learning for Speech Recognition", cites=999)
    assert match([near, exact]) is exact
    assert match([near]) is None
    assert match([exact], cutoff="2020-01") is None
