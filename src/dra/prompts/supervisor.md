# Supervisor Gap-Assessment Prompt (v1)

Today's date: {today}
Iteration: {iteration} / {max_iterations}

Review the `ResearchBrief` and the collected `Finding` items below. Decide whether the evidence is sufficient to write a rigorous, accurate, complete final report, OR whether specific knowledge gaps remain.

<brief>
{brief_json}
</brief>

<collected_findings>
{findings_text}
</collected_findings>

Rules:
1. If all sub-questions in the brief are well covered with primary/authoritative sources (or explicitly confirmed unavailable), set `sufficient = true`.
2. Only set `sufficient = false` when concrete, fillable gaps remain AND `iteration < max_iterations`.
3. Provide up to {max_tasks} targeted `follow_up_tasks` addressing only the missing gaps.
