"""
fs_tools.py - File system tools for an LLM-powered resume assistant.

Four tools are provided:

    read_file(filepath)                  -> dict   Extract text + metadata (PDF, TXT, DOCX)
    list_files(directory, extension)     -> list   File names, sizes, modified dates
    write_file(filepath, content)        -> dict   Write text, creating directories as needed
    search_in_file(filepath, keyword)    -> dict   Case-insensitive search with context

Design notes
------------
* **Never raise to the caller.**  Every tool catches its own errors and returns
  a structured result.  This matters for LLM tool use: the model can read the
  error message and recover (e.g. fix a typo in a path) instead of the whole
  program crashing.
* **Uniform response shape.**  `read_file`, `write_file` and `search_in_file`
  always return a dict with `success` (bool) and `error` (str | None).
  `list_files` returns a list; if the directory cannot be listed it returns a
  one-element list containing `{"error": "..."}`.
* **Optional sandbox.**  If the environment variable ``FS_TOOLS_ROOT`` is set,
  all paths (relative or absolute) must resolve inside that directory.  The
  LLM assistant enables this so the model cannot read or overwrite arbitrary
  files on disk.  When the variable is unset the tools behave like normal
  file functions, which is convenient for scripts and tests.
* **Safe writes.**  `write_file` only writes plain-text formats.  Writing text
  into a ``.pdf`` or ``.docx`` would silently produce a corrupt file.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["read_file", "list_files", "write_file", "search_in_file"]

READABLE_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}
WRITABLE_EXTENSIONS = {".txt", ".md", ".json", ".csv"}


class FileToolError(Exception):
    """Raised internally for expected, user-facing failures (bad path, wrong type...)."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _resolve_path(path: str) -> Path:
    """Turn ``path`` into an absolute Path, enforcing the optional sandbox."""
    if not isinstance(path, str) or not path.strip():
        raise FileToolError("Path must be a non-empty string.")

    root_env = os.environ.get("FS_TOOLS_ROOT")
    root = Path(root_env).resolve() if root_env else None

    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (root or Path.cwd()) / p
    p = p.resolve()

    if root is not None:
        try:
            p.relative_to(root)
        except ValueError:
            raise FileToolError(
                f"Access denied: '{path}' is outside the allowed directory."
            )
    return p


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def _file_metadata(p: Path) -> Dict[str, Any]:
    st = p.stat()
    return {
        "name": p.name,
        "extension": p.suffix.lower(),
        "size_bytes": st.st_size,
        "modified": _iso(st.st_mtime),
    }


def _normalise_extension(extension: Optional[str]) -> Optional[str]:
    """'pdf', '.PDF' and '.pdf' all become '.pdf'."""
    if extension is None or not str(extension).strip():
        return None
    ext = str(extension).strip().lower()
    return ext if ext.startswith(".") else "." + ext


def _extract_pdf(p: Path) -> Tuple[str, Dict[str, Any]]:
    from pypdf import PdfReader  # imported lazily so TXT-only use needs no deps

    reader = PdfReader(str(p))
    if reader.is_encrypted:
        # Many "encrypted" PDFs just have an empty user password.
        if not reader.decrypt(""):
            raise FileToolError("PDF is password-protected and cannot be read.")
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    extra: Dict[str, Any] = {"page_count": len(pages)}
    if reader.metadata:
        if reader.metadata.title:
            extra["title"] = str(reader.metadata.title)
        if reader.metadata.author:
            extra["author"] = str(reader.metadata.author)
    text = "\n\n".join(pages)
    if not text.strip():
        extra["warning"] = (
            "No extractable text found. The PDF may be a scanned image (OCR needed)."
        )
    return text, extra


def _extract_docx(p: Path) -> Tuple[str, Dict[str, Any]]:
    import docx  # python-docx

    document = docx.Document(str(p))
    parts: List[str] = [para.text for para in document.paragraphs]
    # Resumes often put skills / dates in tables, so include those too.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    extra: Dict[str, Any] = {"paragraph_count": len(document.paragraphs)}
    if document.core_properties.author:
        extra["author"] = document.core_properties.author
    return "\n".join(parts).strip(), extra


def _extract_text_file(p: Path) -> Tuple[str, Dict[str, Any]]:
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), {"encoding": enc}
        except UnicodeDecodeError:
            continue
    raise FileToolError("Could not decode file as text.")  # pragma: no cover


def _extract_text(p: Path) -> Tuple[str, Dict[str, Any]]:
    """Dispatch on file extension. Raises FileToolError on any expected problem."""
    if not p.exists():
        raise FileToolError(f"File not found: {p.name}")
    if not p.is_file():
        raise FileToolError(f"Not a file: {p.name}")

    ext = p.suffix.lower()
    if ext not in READABLE_EXTENSIONS:
        raise FileToolError(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Supported: {', '.join(sorted(READABLE_EXTENSIONS))}"
        )
    try:
        if ext == ".pdf":
            return _extract_pdf(p)
        if ext == ".docx":
            return _extract_docx(p)
        return _extract_text_file(p)
    except FileToolError:
        raise
    except ImportError as exc:
        raise FileToolError(f"Missing dependency for {ext} files: {exc}. Run pip install -r requirements.txt")
    except PermissionError:
        raise FileToolError(f"Permission denied reading {p.name}")
    except Exception as exc:  # corrupt PDF/DOCX etc.
        raise FileToolError(f"Failed to parse {p.name} ({type(exc).__name__}): {exc}")


# --------------------------------------------------------------------------- #
# Tool 1: read_file
# --------------------------------------------------------------------------- #
def read_file(filepath: str) -> Dict[str, Any]:
    """
    Read a resume file (PDF, TXT, DOCX; also MD) and extract its text.

    Returns
    -------
    On success::

        {"success": True, "filepath": "...", "content": "<text>",
         "metadata": {"name", "extension", "size_bytes", "modified",
                      "char_count", "word_count", "line_count",
                      + format specific keys such as "page_count"},
         "error": None}

    On failure ``success`` is False, ``content`` is None and ``error`` explains why.
    """
    try:
        p = _resolve_path(filepath)
        text, extra = _extract_text(p)
        metadata = {
            **_file_metadata(p),
            "char_count": len(text),
            "word_count": len(text.split()),
            "line_count": len(text.splitlines()),
            **extra,
        }
        return {
            "success": True,
            "filepath": str(p),
            "content": text,
            "metadata": metadata,
            "error": None,
        }
    except FileToolError as exc:
        return {"success": False, "filepath": filepath, "content": None, "metadata": {}, "error": str(exc)}
    except Exception as exc:  # last-resort safety net
        return {"success": False, "filepath": filepath, "content": None, "metadata": {},
                "error": f"Unexpected error: {type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Tool 2: list_files
# --------------------------------------------------------------------------- #
def list_files(directory: str, extension: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    List the files directly inside ``directory`` (non-recursive), sorted by name.

    Parameters
    ----------
    directory : folder to list.
    extension : optional filter such as ``".pdf"`` or ``"pdf"`` (case-insensitive).

    Returns
    -------
    A list of ``{"name", "path", "extension", "size_bytes", "modified"}`` dicts.
    An empty list means "no matching files".  If the directory is missing or
    inaccessible, a single-element list ``[{"error": "..."}]`` is returned.
    """
    try:
        d = _resolve_path(directory)
        if not d.exists():
            raise FileToolError(f"Directory not found: {directory}")
        if not d.is_dir():
            raise FileToolError(f"Not a directory: {directory}")

        wanted = _normalise_extension(extension)
        results: List[Dict[str, Any]] = []
        for entry in sorted(d.iterdir(), key=lambda e: e.name.lower()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if wanted and entry.suffix.lower() != wanted:
                continue
            results.append({**_file_metadata(entry), "path": str(entry)})
        return results
    except FileToolError as exc:
        return [{"error": str(exc)}]
    except PermissionError:
        return [{"error": f"Permission denied: {directory}"}]
    except Exception as exc:
        return [{"error": f"Unexpected error: {type(exc).__name__}: {exc}"}]


# --------------------------------------------------------------------------- #
# Tool 3: write_file
# --------------------------------------------------------------------------- #
def write_file(filepath: str, content: str) -> Dict[str, Any]:
    """
    Write ``content`` (UTF-8 text) to ``filepath``, creating parent directories.

    Only plain-text extensions are allowed (.txt, .md, .json, .csv) so a
    resume PDF/DOCX can never be overwritten with corrupt data.  An existing
    file is overwritten; the response says so via ``"overwritten": True``.
    """
    try:
        p = _resolve_path(filepath)
        if p.suffix.lower() not in WRITABLE_EXTENSIONS:
            raise FileToolError(
                f"Refusing to write '{p.suffix or '(no extension)'}' files. "
                f"Allowed: {', '.join(sorted(WRITABLE_EXTENSIONS))}"
            )
        if not isinstance(content, str):
            raise FileToolError("Content must be a string.")
        if p.exists() and p.is_dir():
            raise FileToolError(f"'{filepath}' is a directory.")

        overwritten = p.exists()
        created_dirs = not p.parent.exists()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "filepath": str(p),
            "bytes_written": len(content.encode("utf-8")),
            "created_directories": created_dirs,
            "overwritten": overwritten,
            "error": None,
        }
    except FileToolError as exc:
        return {"success": False, "filepath": filepath, "error": str(exc)}
    except PermissionError:
        return {"success": False, "filepath": filepath, "error": f"Permission denied writing {filepath}"}
    except OSError as exc:
        return {"success": False, "filepath": filepath, "error": f"OS error: {exc}"}
    except Exception as exc:
        return {"success": False, "filepath": filepath, "error": f"Unexpected error: {type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Tool 4: search_in_file
# --------------------------------------------------------------------------- #
def search_in_file(
    filepath: str,
    keyword: str,
    context_chars: int = 80,
    max_matches: int = 50,
) -> Dict[str, Any]:
    """
    Case-insensitive keyword search in a resume (PDF, TXT, DOCX), with context.

    Parameters
    ----------
    keyword       : text to look for (treated literally, not as a regex).
    context_chars : characters of surrounding text to include on each side.
    max_matches   : cap on returned matches (``total_matches`` is still exact).

    Returns
    -------
    ::

        {"success": True, "filepath": "...", "keyword": "python",
         "total_matches": 3, "returned_matches": 3, "truncated": False,
         "matches": [{"match": "Python", "line_number": 12, "position": 480,
                      "context": "...built APIs in Python and Flask..."}],
         "error": None}

    ``line_number`` refers to lines of the *extracted* text, which for PDFs may
    differ from the visual layout.
    """
    try:
        if not isinstance(keyword, str) or not keyword.strip():
            raise FileToolError("Keyword must be a non-empty string.")
        context_chars = max(0, int(context_chars))
        max_matches = max(1, int(max_matches))

        p = _resolve_path(filepath)
        text, _ = _extract_text(p)

        pattern = re.compile(re.escape(keyword.strip()), re.IGNORECASE)
        all_matches = list(pattern.finditer(text))

        matches = []
        for m in all_matches[:max_matches]:
            start = max(0, m.start() - context_chars)
            end = min(len(text), m.end() + context_chars)
            snippet = " ".join(text[start:end].split())  # collapse newlines/whitespace
            matches.append({
                "match": m.group(0),
                "line_number": text.count("\n", 0, m.start()) + 1,
                "position": m.start(),
                "context": ("..." if start > 0 else "") + snippet + ("..." if end < len(text) else ""),
            })

        return {
            "success": True,
            "filepath": str(p),
            "keyword": keyword.strip(),
            "total_matches": len(all_matches),
            "returned_matches": len(matches),
            "truncated": len(all_matches) > len(matches),
            "matches": matches,
            "error": None,
        }
    except FileToolError as exc:
        return {"success": False, "filepath": filepath, "keyword": keyword, "total_matches": 0,
                "matches": [], "error": str(exc)}
    except (TypeError, ValueError) as exc:
        return {"success": False, "filepath": filepath, "keyword": keyword, "total_matches": 0,
                "matches": [], "error": f"Invalid argument: {exc}"}
    except Exception as exc:
        return {"success": False, "filepath": filepath, "keyword": keyword, "total_matches": 0,
                "matches": [], "error": f"Unexpected error: {type(exc).__name__}: {exc}"}
