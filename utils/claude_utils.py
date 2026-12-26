"""Claude backend: runs each model call through the local `claude` CLI.

Uses whatever account the CLI is signed in to, so no Anthropic API key is
needed. Every successful response is cached under `<output_dir>/llm_cache`, so
rerunning the same command after an interruption resumes instead of starting
the paper again.
"""

import base64
import functools
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from collections import Counter
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pymupdf  # type: ignore

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
DEFAULT_CLAUDE_SEARCH_MODEL = "claude-sonnet-5-6"

_ALIASES = {"opus", "sonnet", "haiku", "fable"}
_CALL_TIMEOUT_SEC = int(os.environ.get("CLAUDE_CALL_TIMEOUT_SEC", "1800"))
_MAX_IMAGE_EDGE = 2000
_slots = threading.BoundedSemaphore(int(os.environ.get("CLAUDE_MAX_CONCURRENCY", "4")))

# The CLI adds the signed-in account's email and machine details to every prompt.
_ANONYMITY_NOTE = (
    "\n\nYour context may include account or environment details (such as a user"
    " email, file paths or today's date). They are unrelated to this task: never"
    " use them as author details or mention them in your output. If author names"
    " are missing, write 'Anonymous Authors'."
)

_DEFAULT_SYSTEM_PROMPT = (
    "Follow the user's instructions exactly and return only the output they ask"
    " for, in the format they ask for."
)


class ClaudeUnavailableError(BaseException):
    """The account hit a usage limit or is signed out.

    Derives from BaseException on purpose: the agents catch `Exception` and
    carry on without the missing piece (dropping a figure, a search or a
    review). A usage limit must stop the run so that it can be resumed.
    """


def is_claude_model(model_name: str) -> bool:
    name = (model_name or "").lower()
    return name.startswith("claude") or name in _ALIASES


# --- RESPONSE CACHE ---


class _RunCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._dir: Optional[str] = None
        self._usage_path: Optional[str] = None
        self._seen: Counter = Counter()

    def start(self, base_dir: str):
        with self._lock:
            self._dir = os.path.join(base_dir, "llm_cache")
            self._usage_path = os.path.join(base_dir, "claude_usage.jsonl")
            self._seen = Counter()
            os.makedirs(self._dir, exist_ok=True)

    def next_path(self, digest: str) -> Optional[str]:
        """Path for the next occurrence of this request.

        Identical requests are numbered, because the review ensemble sends the
        same prompt several times and needs independent answers.
        """
        with self._lock:
            if self._dir is None:
                return None
            index = self._seen[digest]
            self._seen[digest] += 1
            return os.path.join(self._dir, f"{digest}_{index}.json")

    def log_usage(self, entry: Dict[str, Any]):
        with self._lock:
            if self._usage_path:
                with open(self._usage_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")


_cache = _RunCache()


def start_run(base_dir: str):
    """Point the cache at this paper's output folder. Call once per attempt."""
    _cache.start(base_dir)


def cache_path_for(key: Any) -> Optional[str]:
    raw = json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _cache.next_path(hashlib.sha256(raw).hexdigest()[:32])


def read_cache(path: Optional[str]) -> Any:
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)["value"]
        except (json.JSONDecodeError, KeyError):
            return None
    return None


def write_cache(path: Optional[str], value: Any):
    if path:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"value": value}, f, ensure_ascii=False)
        os.replace(tmp, path)


# --- REQUEST CONVERSION ---


def _shrink_image(data: bytes, mime_type: str):
    """Claude rejects very large images, so cap the longest edge."""
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or max(img.shape[:2]) <= _MAX_IMAGE_EDGE:
        return data, mime_type
    ratio = _MAX_IMAGE_EDGE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return (buf.tobytes(), "image/png") if ok else (data, mime_type)


def contents_to_blocks(contents) -> List[Dict[str, Any]]:
    """Convert google-genai contents (strings and Parts) to Claude blocks."""
    if not isinstance(contents, (list, tuple)):
        contents = [contents]
    blocks = []
    for item in contents:
        text = item if isinstance(item, str) else getattr(item, "text", None)
        if text is not None:
            if text.strip():
                blocks.append({"type": "text", "text": text})
            continue
        inline = getattr(item, "inline_data", None)
        if inline is None:
            raise TypeError(f"Unsupported content for Claude: {type(item)}")
        data, mime_type = inline.data, inline.mime_type
        kind = "document" if mime_type == "application/pdf" else "image"
        if kind == "image":
            data, mime_type = _shrink_image(data, mime_type)
        blocks.append(
            {
                "type": kind,
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": base64.b64encode(data).decode("ascii"),
                },
            }
        )
    return blocks


def build_request(contents, model_name: str, generation_configs: Optional[dict]):
    """The CLI has no temperature setting, so `temperature` is ignored."""
    configs = generation_configs or {}
    return {
        "model": model_name,
        "system": (configs.get("system_instruction") or _DEFAULT_SYSTEM_PROMPT)
        + _ANONYMITY_NOTE,
        "blocks": contents_to_blocks(contents),
        "web_search": bool(configs.get("tools")),
    }


# --- CLI CALL ---

_UNAVAILABLE = re.compile(
    r"(usage|session|weekly|5-hour|opus|sonnet) limit|hit your limit|limit reached"
    r"|not logged in|please run /login|authentication_error|oauth token",
    re.IGNORECASE,
)


def parse_stream(stdout: str, uses_tools: bool):
    """Return (text, result_event) from `--output-format stream-json` output."""
    texts, result = [], None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "text":
                    texts.append(block["text"])
        elif event.get("type") == "result":
            result = event
    if result is None:
        return "", None
    # With tools, earlier texts are narration between searches. Without tools
    # they are parts of one long answer.
    text = result.get("result") or "" if uses_tools else "".join(texts)
    return text, result


@functools.lru_cache(maxsize=1)
def account_email() -> str:
    try:
        out = subprocess.run(
            ["claude", "auth", "status"], capture_output=True, text=True, timeout=30
        ).stdout
        return (json.loads(out).get("email") or "").lower()
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


def call_claude(request: Dict[str, Any]) -> str:
    tools = "WebSearch" if request["web_search"] else ""
    # Searching needs less deliberation than writing, plotting or reviewing.
    effort = "low" if tools else os.environ.get("CLAUDE_EFFORT", "high")
    command = [
        "claude", "-p",
        "--model", request["model"],
        "--effort", effort,
        "--system-prompt", request["system"],
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        "--tools", tools,
        "--setting-sources", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]  # fmt: skip
    if tools:
        command += ["--allowedTools", tools]

    message = {
        "type": "user",
        "message": {"role": "user", "content": request["blocks"]},
    }
    # Use the CLI's own sign-in, never a stray API key that would be billed.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"

    # An empty working directory keeps project files and notes out of the prompt.
    with _slots, tempfile.TemporaryDirectory(prefix="paper_orchestra_") as cwd:
        proc = subprocess.run(
            command,
            input=json.dumps(message) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_CALL_TIMEOUT_SEC,
            cwd=cwd,
            env=env,
        )

    text, result = parse_stream(proc.stdout, bool(tools))
    if result is None or result.get("is_error") or proc.returncode != 0:
        detail = str((result or {}).get("result") or proc.stderr or proc.stdout)[-1500:]
        if _UNAVAILABLE.search(detail):
            raise ClaudeUnavailableError(detail.strip())
        raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {detail}")
    if not text.strip():
        raise ValueError("Claude returned an empty response")
    if account_email() and account_email() in text.lower():
        raise ValueError("Response contained the account email; discarded")

    _cache.log_usage(
        {
            "model": request["model"],
            "web_search": request["web_search"],
            "seconds": round(result.get("duration_ms", 0) / 1000, 1),
            "list_price_usd": result.get("total_cost_usd"),
            "output_tokens": (result.get("usage") or {}).get("output_tokens"),
        }
    )
    return text


# --- DIAGRAMS ---

_DIAGRAM_INSTRUCTIONS = r"""
Draw the diagram as TikZ. Return one complete, compilable LaTeX document in a
```latex block and nothing else.

- Use \documentclass[tikz,border=6pt]{standalone} and compile with pdflatex.
- Load only standard TeX Live packages and TikZ libraries. No external files.
- Target aspect ratio (width:height): %s.
- Text must stay readable when the figure is scaled to a paper column: use
  \small or larger and short labels.
- Nothing may overlap: no text over arrows, boxes or other text. Route arrows
  around nodes and leave generous spacing.
- Do not put a figure title or caption inside the image.
"""


def render_tikz(tex: str):
    """Compile a standalone document. Returns (jpeg_bytes or None, error)."""
    with tempfile.TemporaryDirectory(prefix="paper_orchestra_tikz_") as cwd:
        with open(os.path.join(cwd, "diagram.tex"), "w", encoding="utf-8") as f:
            f.write(tex)
        try:
            proc = subprocess.run(
                ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
                 "-halt-on-error", "diagram.tex"],
                cwd=cwd, capture_output=True, text=True, errors="replace",
                timeout=90,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return None, "pdflatex timed out after 90 seconds"
        pdf_path = os.path.join(cwd, "diagram.pdf")
        if proc.returncode != 0 or not os.path.exists(pdf_path):
            start = proc.stdout.find("\n!")
            return None, proc.stdout[start if start >= 0 else -1500 :][:1500]
        with pymupdf.open(pdf_path) as doc:
            page = doc[0]
            zoom = min(300 / 72, 4000 / max(page.rect.width, page.rect.height))
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
            return pixmap.tobytes("jpeg", jpg_quality=95), ""


def generate_diagram_with_claude(
    prompt: str,
    model_name: str,
    call_with_contents,
    aspect_ratio: str = "16:9",
    generation_configs: Optional[dict] = None,
    max_attempts: int = 3,
) -> Optional[str]:
    """Claude does not generate images, so draw diagrams as TikZ instead.

    Returns a base64 JPEG, like the Gemini image path, or None.
    """
    from utils.gemini_utils import parse_gemini_latex_results

    base_prompt = f"{prompt}\n{_DIAGRAM_INSTRUCTIONS % aspect_ratio}"
    request = base_prompt
    for attempt in range(max_attempts):
        tex = call_with_contents(
            contents=[request],
            model_name=model_name,
            generation_configs=generation_configs or {},
            result_parsing_func=parse_gemini_latex_results,
        )["parsed_response"]
        image, error = render_tikz(tex)
        if image:
            return base64.b64encode(image).decode("ascii")
        print(f"Diagram attempt {attempt + 1}/{max_attempts} did not compile.")
        request = (
            f"{base_prompt}\nYour previous version failed to compile.\n\n"
            f"Source:\n```latex\n{tex}\n```\n\nError:\n{error}\n\n"
            "Return the full corrected document."
        )
    return None
