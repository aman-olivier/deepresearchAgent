# Research Brief Prompt (v1)

Today's date: {today}

Convert the conversation into a crisp, self-contained `ResearchBrief`.

<conversation>
{conversation}
</conversation>

Requirements:
1. Preserve the user's language (`fr` or `en`) in `language` and in all text fields.
2. `core_question`: the exact primary question to answer.
3. `sub_questions`: 2 to 5 concrete sub-questions covering all dimensions needed for a thorough answer.
4. `scope`: explicit boundaries (timeframe, geography, entities).
5. `constraints`: source quality expectations (prefer primary docs, official changelogs, peer-reviewed / arXiv papers; avoid SEO aggregators).
6. `success_criteria`: verifiable criteria for the final report (grounded claims, numbered `[n]` citations, explicit limitations if data is missing).
