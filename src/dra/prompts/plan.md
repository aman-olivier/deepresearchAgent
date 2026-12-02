# Research Plan Prompt (v1)

Today's date: {today}
Maximum parallel tasks: {max_tasks}

Decompose the `ResearchBrief` below into independent, non-overlapping `ResearchTask` items that can be executed in parallel by isolated researchers.

<brief>
{brief_json}
</brief>

Rules:
1. Generate between 1 and {max_tasks} focused tasks (`task-1`, `task-2`, ...). For simple or unanswerable factual checks, 1-2 tasks suffice.
2. Each task must specify 2-4 concrete search queries in `queries`.
3. Set `preferred_sources` to `"academic"` for scientific/paper-heavy topics, `"both"` for hybrid tech/research questions, or `"web"` otherwise.
4. Set `requires_academic_search = true` if peer-reviewed or arXiv papers are central to answering the brief.
