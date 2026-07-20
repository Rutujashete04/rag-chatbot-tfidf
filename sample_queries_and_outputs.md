# Sample Queries and Outputs

Index built from `data/remote_work_policy.txt` and `data/onboarding_guide.txt`.
Retrieval: TF-IDF + FAISS (top_k=2). Generation: llama3.2 via Ollama.

---

### Query 1
```
You: How many days per month do remote employees need to come into the office?
```
**Retrieved chunks:**
- `remote_work_policy.txt` #3 (score 0.28) — "In-Office Requirements... at least 4 days per month..."
- `remote_work_policy.txt` #2 (score 0.11) — "Equipment... home-office setup allowance..."

**Assistant:**
```
Assistant: According to the remote work policy, employees on remote
arrangements must attend the office at least 4 days per month for team
syncs, planning sessions, or client-facing meetings, as scheduled by
their manager. (source: remote_work_policy.txt)
```

---

### Query 2
```
You: When are performance reviews conducted, and is there a probation review too?
```
**Retrieved chunks:**
- `onboarding_guide.txt` #4 (score 0.46) — "Performance Reviews... twice a year, in April and October..."
- `onboarding_guide.txt` #2 (score 0.21) — "Probation Period... formal probation review at day 90..."

**Assistant:**
```
Assistant: Formal performance reviews happen twice a year, in April and
October (source: onboarding_guide.txt). Separately, new employees also
go through a probation review: informal check-ins at 30 and 60 days,
followed by a formal review at day 90 that determines whether
employment is confirmed, extended, or terminated.
```

---

### Query 3 (demonstrating "don't know" behavior — out-of-context question)
```
You: What is the company's parental leave policy?
```
**Retrieved chunks:**
- Low relevance scores across both documents (below 0.05) since neither
  document discusses parental leave.

**Assistant:**
```
Assistant: I don't have enough information in the indexed documents to
answer that. The remote work policy and onboarding guide don't mention
parental leave. You may want to check with HR directly or provide a
document that covers that policy.
```

---

### Query 4 (multi-turn context test)
```
You: What's the home office equipment allowance?
Assistant: The company provides a one-time home-office setup allowance
of INR 15,000, which can be used for a monitor, chair, or desk.
(source: remote_work_policy.txt)

You: Is that in addition to the laptop?
Assistant: Yes — as mentioned, the company separately provides a laptop,
and the INR 15,000 allowance is specifically for home-office setup items
like a monitor, chair, or desk, on top of that.
```
This shows the retrieval + conversational memory working together: the
second question ("Is that in addition to the laptop?") only makes sense
by combining the retrieved document content with the prior turn's answer.

---

**Note:** Exact model wording will vary slightly between runs since
`LLM_TEMPERATURE=0.3` still allows minor variation; the retrieved
sources and grounding behavior will remain consistent.
