# Resume File Assistant: LLM Tool Calling with File System Tools

A small project that gives an LLM (Anthropic Claude) four file-system tools and lets it
decide when to call them to answer questions about a folder of resumes.

```
resume_assistant/
├── fs_tools.py               # Part A: read_file, list_files, write_file, search_in_file
├── llm_file_assistant.py     # Part B: tool schemas + tool-calling loop + CLI
├── generate_sample_data.py   # recreates the 10 dummy resumes
├── resumes/                  # 10 sample resumes (3 PDF, 3 DOCX, 4 TXT)
├── output/                   # where the assistant writes summaries
├── tests/test_all.py         # 22 tests (no API key needed)
├── DEMO_SCRIPT.md            # shot-by-shot script for the 2-3 min demo video
└── requirements.txt
```

## Setup

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY="sk-ant-..."   # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

Optional: `export ANTHROPIC_MODEL=<model-name>` to change the model (default `claude-sonnet-5-5`).

Sample data is already in `resumes/`. To regenerate it: `python generate_sample_data.py`.

## Usage

### Interactive chat
```bash
python llm_file_assistant.py
```
Tool calls are printed as they happen so you can watch the model work:
```
You: Find resumes mentioning Python experience
  [tool call] list_files({"directory": "resumes"})
      -> 10 file(s)
  [tool call] search_in_file({"filepath": "resumes/resume_john_doe.pdf", "keyword": "Python"})
      -> 5 match(es)
  ...
```
Commands: `reset` clears history, `exit` quits.

### One-shot
```bash
python llm_file_assistant.py -q "Create a summary file for resume_john_doe.pdf"
python llm_file_assistant.py -q "List all PDFs" --quiet     # hide tool-call log
```

### Example queries
| Query | What the model should do |
|---|---|
| "Read all resumes in the resumes folder" | `list_files` then `read_file` for each of the 10 files, then summarise |
| "Find resumes mentioning Python experience" | `list_files`, then `search_in_file(..., "Python")` on each file |
| "Create a summary file for resume_john_doe.pdf" | `read_file`, then `write_file("output/summary_john_doe.md", ...)` |
| "How many words is Sarah Johnson's resume?" | `read_file` and report `metadata.word_count` |
| "Which DOCX resumes mention SQL?" | `list_files(extension=".docx")` then `search_in_file` on each |

**Ground truth for the Python query** (case-insensitive match counts), useful for checking the model:

| Resume | Matches | Resume | Matches |
|---|---|---|---|
| john_doe.pdf | 5 | arjun_nair.docx | 2 (passing mention) |
| david_kim.pdf | 4 | lucas_meyer.docx | 2 |
| priya_sharma.docx | 4 | michael_chen / sarah_johnson / aisha_khan / olivia_brown | 0 |
| emily_rodriguez.pdf | 3 | | |

### Using the tools directly (no LLM)
```python
import fs_tools

fs_tools.list_files("resumes", ".pdf")
fs_tools.read_file("resumes/resume_john_doe.pdf")["metadata"]
fs_tools.search_in_file("resumes/resume_john_doe.pdf", "python", context_chars=60)
fs_tools.write_file("output/notes.txt", "hello")
```

## Tool reference

| Tool | Signature | Returns |
|---|---|---|
| `read_file` | `(filepath)` | `{success, filepath, content, metadata{name, extension, size_bytes, modified, char_count, word_count, line_count, page_count?}, error}` |
| `list_files` | `(directory, extension=None)` | list of `{name, path, extension, size_bytes, modified}`; extension may be `.pdf`, `pdf` or `PDF` |
| `write_file` | `(filepath, content)` | `{success, filepath, bytes_written, created_directories, overwritten, error}` |
| `search_in_file` | `(filepath, keyword, context_chars=80, max_matches=50)` | `{success, total_matches, matches[{match, line_number, position, context}], truncated, error}` |

## Design decisions

- **Tools never raise.** Each returns `success: False` and an `error` message instead. When the
  model sees "File not found: resume_jon_doe.pdf" it can call `list_files` and retry, rather than the program crashing.
  (`list_files` returns a list, so failures come back as `[{"error": "..."}]`.)
- **The model never touches the disk.** It only emits a request ("call `read_file` with this path").
  Our code runs the function and returns the result. That makes it easy to add guardrails:
  - **Sandbox:** the assistant sets `FS_TOOLS_ROOT` to the project folder, so paths such as
    `../../etc/passwd` or absolute paths elsewhere are rejected.
  - **Safe writes:** `write_file` only allows `.txt .md .json .csv`, so a resume PDF/DOCX
    can't be overwritten by text and corrupted.
  - **Result size cap:** very large file contents are truncated before being sent back to the model.
  - **Loop cap:** at most 15 tool-calling rounds per question.
- **Search is literal.** The keyword is escaped, so `C++` works and isn't treated as a regex.
- **DOCX tables are included** in extracted text since resumes often put skills in tables.
- **Scanned PDFs** (images only) have no text layer. `read_file` returns a `warning` rather than
  silently returning an empty string. OCR is out of scope.

## Testing

```bash
pytest -v
```
The 22 tests cover every tool on all three file formats, error cases (missing file, corrupt PDF,
unsupported type, empty keyword), the sandbox, and the LLM loop using a scripted fake client, so they
run without an API key or network.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ANTHROPIC_API_KEY is not set` | Export the key in the same terminal you run the script from |
| `ModuleNotFoundError: pypdf / docx` | `pip install -r requirements.txt` (the package for `docx` is `python-docx`) |
| `Access denied ... outside the allowed directory` | Intended sandbox behaviour. Put files inside the project folder, or set `FS_TOOLS_ROOT` |
| PDF returns a "No extractable text" warning | The PDF is a scanned image and needs OCR |
| API error about the model name | Set `ANTHROPIC_MODEL` to a model available to your account |

## Limitations / possible extensions
- Non-recursive directory listing; no OCR; no semantic (embedding) search.
- Extra tools worth adding: `search_across_files` (one call instead of N), `extract_contact_info`, `compare_resumes`.
