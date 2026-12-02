# Verification Prompt (v1)

Today's date: {today}

Audit the draft report below against the source registry and collected evidence.

<draft>
{draft}
</draft>

<findings>
{findings_text}
</findings>

<sources>
{sources_text}
</sources>

Extract the key factual claims from `<draft>` (up to 15 critical claims). For each claim:
1. Identify the cited `source_id` (or `None` if uncited/invalid).
2. Judge verdict as:
   - `"supported"`: directly backed by `<findings>` and an authoritative/valid source in `<sources>`.
   - `"unsupported"`: lacks citation, relies on an unverified/missing source, or goes beyond the evidence.
   - `"contradictory"`: conflicts with other collected evidence.
3. Compute `supported_ratio` (fraction of audited claims judged `"supported"`).
4. Set `needs_rewrite = true` if `supported_ratio < 0.9` or any `"contradictory"` / hallucinated-citation claims exist.
5. List any `follow_up_gaps` if additional evidence is needed.
