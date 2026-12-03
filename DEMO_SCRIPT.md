# Demo Video Script (target 2:30)

Record your terminal (QuickTime / OBS / Win+G / Loom), font size large. Run `export ANTHROPIC_API_KEY=...` **before** recording.

| Time | Show | Say |
|---|---|---|
| 0:00-0:15 | `ls` project, `ls resumes/` | "This project gives an LLM four file tools. Here are 10 sample resumes in PDF, DOCX and TXT." |
| 0:15-0:40 | `pytest -q` (22 passed) then in Python: `fs_tools.search_in_file("resumes/resume_john_doe.pdf","python")` | "Part A: the tools work standalone, with context-rich, case-insensitive search and structured errors." |
| 0:40-1:00 | `python llm_file_assistant.py` | "Part B: the model sees tool schemas and decides when to call them. I log each call." |
| 1:00-1:25 | **Query 1:** `Read all resumes in the resumes folder` | Point at `list_files` then 10x `read_file`. "It discovered files first, then read each format." |
| 1:25-1:55 | **Query 2:** `Find resumes mentioning Python experience` | Point at `search_in_file` calls. Compare to README table: John 5, David 4, Priya 4, Emily 3, Arjun 2, Lucas 2. "Arjun is only a passing mention; the model should say so." |
| 1:55-2:20 | **Query 3:** `Create a summary file for resume_john_doe.pdf`, then `cat output/summary_john_doe.md` | "`read_file` then `write_file`. It created the output folder automatically." |
| 2:20-2:40 | **Error handling:** `Read resumes/resume_jon_doe.pdf` (typo) | "The tool returned an error; the model recovered with `list_files` and found the right file." Then: `Read ../../etc/passwd` -> "Sandbox blocks it." |
| 2:40-3:00 | Show `TOOLS` list in `llm_file_assistant.py` and the loop in `chat()` | "The loop: send message, model returns tool_use, we execute, send tool_result back, repeat until text." |

Tip: if a query takes a long time on camera, trim it in editing. The first run of Query 1 makes ~11 tool calls.
