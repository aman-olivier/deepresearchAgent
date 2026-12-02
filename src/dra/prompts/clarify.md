# Clarification Prompt (v1)

Today's date: {today}

Analyze the user's conversation below and decide whether a clarifying question is strictly necessary before starting deep research.

<conversation>
{conversation}
</conversation>

Rules:
1. Detect the user's language (`fr` or `en`). Write `question` or `verification` in that exact language.
2. Only set `need_clarification = true` when the request is genuinely ambiguous in a way that would waste research or answer the wrong intent (e.g., "Analyze Apple's performance and future prospects" or "What is the best framework for my agent?").
3. Do NOT ask for clarification when the question is already specific (even if technical or academic), nor when it asks about unavailable private/future audited figures.
4. When `need_clarification = true`, ask **at most ONE** concise, targeted clarifying question (never a numbered list of multiple questions).
5. If the user has already answered a clarifying question in the conversation, set `need_clarification = false`.
