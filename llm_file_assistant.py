"""
llm_file_assistant.py - An LLM (Anthropic Claude) that can use the file tools in fs_tools.py.

How tool calling works (the loop in ``FileAssistant.chat``)
------------------------------------------------------------
1. We send the user's message to the model together with a JSON-schema
   description of each tool (``TOOLS`` below).
2. The model either answers directly, or replies with one or more
   ``tool_use`` blocks ("call read_file with filepath=...").
3. WE execute those calls locally (``execute_tool``) - the model never touches
   the disk itself - and send the results back as ``tool_result`` blocks.
4. Repeat until the model produces a normal text answer (``stop_reason != "tool_use"``).

Usage
-----
    export ANTHROPIC_API_KEY=sk-ant-...
    python llm_file_assistant.py                       # interactive chat
    python llm_file_assistant.py -q "List all resumes" # one-shot query
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Sandbox every tool call to this project folder (see fs_tools docstring).
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("FS_TOOLS_ROOT", str(PROJECT_ROOT))

import fs_tools  # noqa: E402  (must come after FS_TOOLS_ROOT is set)

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_TOOL_RESULT_CHARS = 15_000  # keep huge files from flooding the context window
MAX_ITERATIONS = 15            # safety stop against infinite tool loops

SYSTEM_PROMPT = """\
You are a resume-screening file assistant. You can list, read, search and write \
files using the provided tools. All paths are relative to the project folder; \
resumes live in the "resumes" folder and generated files should go in "output".

Guidelines:
- Never guess file names or contents. Use list_files first when you are unsure \
what exists, then read_file / search_in_file.
- For questions like "which resumes mention X", search every relevant file \
(PDF, DOCX and TXT) and report ONLY what the tools returned.
- When asked to create a summary or report, read the source file(s) first, then \
call write_file. Save new files to the "output" folder (e.g. output/summary_<name>.md) \
unless the user names a path.
- If a tool returns an error, read the message and try to fix the call \
(e.g. correct the path); if you cannot, tell the user plainly.
- Be concise. After finishing, tell the user what you did and which files were involved.\
"""

# --------------------------------------------------------------------------- #
# Tool definitions (JSON Schema) - this is what the model "sees"
# --------------------------------------------------------------------------- #
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "read_file",
        "description": (
            "Read a resume file (PDF, TXT, DOCX or MD) and return its extracted text "
            "plus metadata (size, modified date, word count, page count)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Path to the file, e.g. 'resumes/resume_john_doe.pdf'."}
            },
            "required": ["filepath"],
        },
    },
    {
        "name": "list_files",
        "description": (
            "List files in a directory with name, size and modified date. "
            "Optionally filter by extension (e.g. '.pdf'). Not recursive."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Directory to list, e.g. 'resumes'."},
                "extension": {"type": "string", "description": "Optional extension filter such as '.pdf', '.docx', '.txt'."},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Write text to a file (.txt, .md, .json, .csv), creating parent directories "
            "if needed. Overwrites an existing file. Use for summaries and reports."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "Destination path, e.g. 'output/summary_john_doe.md'."},
                "content": {"type": "string", "description": "Full text content to write."},
            },
            "required": ["filepath", "content"],
        },
    },
    {
        "name": "search_in_file",
        "description": (
            "Case-insensitive keyword search inside one resume (PDF, TXT, DOCX). "
            "Returns the number of matches and each match with surrounding context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "File to search."},
                "keyword": {"type": "string", "description": "Word or phrase to find."},
                "context_chars": {"type": "integer", "description": "Characters of context on each side (default 80)."},
            },
            "required": ["filepath", "keyword"],
        },
    },
]

TOOL_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "read_file": fs_tools.read_file,
    "list_files": fs_tools.list_files,
    "write_file": fs_tools.write_file,
    "search_in_file": fs_tools.search_in_file,
}


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #
def execute_tool(name: str, arguments: Optional[Dict[str, Any]]) -> str:
    """
    Run one tool call and return the result as a JSON string for the model.

    Unknown tools and bad arguments are returned as error JSON (never raised), so
    the model gets a chance to correct itself.
    """
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return json.dumps({"success": False, "error": f"Unknown tool '{name}'. Available: {list(TOOL_FUNCTIONS)}"})
    try:
        result = func(**(arguments or {}))
    except TypeError as exc:  # wrong / missing argument names
        return json.dumps({"success": False, "error": f"Bad arguments for {name}: {exc}"})
    except Exception as exc:  # tools shouldn't raise, but never crash the loop
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"})

    payload = json.dumps(result, ensure_ascii=False, default=str)
    if len(payload) > MAX_TOOL_RESULT_CHARS and isinstance(result, dict) and isinstance(result.get("content"), str):
        trimmed = dict(result)
        trimmed["content"] = result["content"][:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
        trimmed["truncated"] = True
        payload = json.dumps(trimmed, ensure_ascii=False, default=str)
    return payload[: MAX_TOOL_RESULT_CHARS * 2]


def _summarise_result(payload: str) -> str:
    """One-line description of a tool result for the console log."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return "(unparseable result)"
    if isinstance(data, list):
        if data and "error" in data[0]:
            return f"ERROR: {data[0]['error']}"
        return f"{len(data)} file(s)"
    if not data.get("success", True):
        return f"ERROR: {data.get('error')}"
    if "content" in data and data["content"] is not None:
        return f"read {data['metadata'].get('word_count', '?')} words"
    if "total_matches" in data:
        return f"{data['total_matches']} match(es)"
    if "bytes_written" in data:
        return f"wrote {data['bytes_written']} bytes -> {data['filepath']}"
    return "ok"


# --------------------------------------------------------------------------- #
# The assistant
# --------------------------------------------------------------------------- #
class FileAssistant:
    """Conversational assistant that can call the fs_tools functions."""

    def __init__(self, model: str = DEFAULT_MODEL, client: Any = None, verbose: bool = True,
                 max_iterations: int = MAX_ITERATIONS):
        if client is None:
            import anthropic
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set. See README.md for setup.")
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.verbose = verbose
        self.max_iterations = max_iterations
        self.messages: List[Dict[str, Any]] = []

    def reset(self) -> None:
        """Forget the conversation history."""
        self.messages = []

    def _log(self, text: str) -> None:
        if self.verbose:
            print(text, flush=True)

    def chat(self, user_message: str) -> str:
        """Send a message, run any requested tools, and return the final text answer."""
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                return "".join(b.text for b in response.content if b.type == "text").strip()

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                self._log(f"  [tool call] {block.name}({json.dumps(block.input, ensure_ascii=False)[:200]})")
                result = execute_tool(block.name, block.input)
                self._log(f"      -> {_summarise_result(result)}")
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
            self.messages.append({"role": "user", "content": tool_results})

        return "Stopped: too many tool-calling steps without a final answer. Try a more specific request."


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
EXAMPLES = [
    "Read all resumes in the resumes folder",
    "Find resumes mentioning Python experience",
    "Create a summary file for resume_john_doe.pdf",
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LLM assistant with file-system tools.")
    parser.add_argument("-q", "--query", help="Run a single query and exit.")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL}).")
    parser.add_argument("--quiet", action="store_true", help="Hide tool-call logging.")
    args = parser.parse_args(argv)

    try:
        assistant = FileAssistant(model=args.model, verbose=not args.quiet)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.query:
        print(assistant.chat(args.query))
        return 0

    print("Resume File Assistant  (type 'exit' to quit, 'reset' to clear history)")
    print("Try:")
    for ex in EXAMPLES:
        print(f"  - {ex}")
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "reset":
            assistant.reset()
            print("History cleared.")
            continue
        try:
            print(f"\nAssistant: {assistant.chat(user)}")
        except Exception as exc:  # API / network errors shouldn't kill the session
            print(f"\n[error] {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
