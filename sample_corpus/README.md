# Sample corpus

A tiny, fictional documentation set for the "Orbit" internal platform, used to try the
product immediately (it is **not** the evaluation benchmark; HotpotQA lives separately in
`rag_chain/evaluation/benchmarks/`). All names, URLs and policies are invented.

| File | Format | Covers |
|---|---|---|
| `platform-onboarding.md` | Markdown | SSO, VPN, staging/production access requests |
| `deployment-guide.html` | HTML | pipeline stages, canary rollback, freezes, manual rollback |
| `incident-runbook.pdf` | PDF (2 pages) | severity levels, Incident Commander, on-call, postmortems |
| `service-limits.txt` | Plain text | rate limits, timeouts, payload size, retention |

Load it with `python -m api.seed` (from `rag_chain/`), or let Docker Compose seed an empty index on start.

Example questions:

- Simple: *How long does staging access last before it must be renewed?*
- Multi-source: *During a SEV-1 incident, can I roll back a deployment, who has to approve it, and when is the postmortem due?*
- Insufficient evidence: *What is the company's parental leave policy?*
