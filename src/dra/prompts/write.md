# Single Writer Prompt (v1)

Today's date: {today}
Target language: {language}

Write the final, cohesive research report in **{language}** based strictly on the `ResearchBrief`, verified `Finding` items, and `Sources` registry below.

<brief>
{brief_json}
</brief>

<findings>
{findings_text}
</findings>

<available_sources>
{sources_text}
</available_sources>

<limitations_and_budget_notes>
{limitations}
</limitations_and_budget_notes>

Strict Rules:
1. Respond strictly in `{language}` (`fr` = French, `en` = English).
2. Cite sources inline using numbered citations `[1]`, `[2]`, ... matching the exact numbered `## Sources` list at the end of the report, AND only cite sources present in `<available_sources>`.
3. Never invent URLs, numbers, paper IDs, or facts not supported by `<findings>`.
4. If information was unavailable or budget/time limits ended research early, state those limitations transparently in a dedicated section.
5. Output clean, well-structured Markdown with an executive summary, clear sections, comparative tables where helpful, and `## Sources`.
