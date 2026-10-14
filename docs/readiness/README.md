# Product readiness ledger

Start with the [completion plan](../COMPLETION_PLAN.md) for priorities, dependencies and release gates.

The detailed source audit is split into:

- [Stages 1–3, differentiability, sketching and picking](stages-1-3.md).
- [Stages 4–6 and interaction](stages-4-6.md).
- [Stages 7–9 and cross-cutting requirements](stages-7-9.md).

`Ready` identifies the scoped implemented capability, not physical certification of arbitrary designs. `Partial` and `Missing` carry explicit remaining acceptance criteria. `Requires external evidence` identifies requirements that cannot be completed by code alone. Other statuses can also depend on external measurements.

Keep requirement IDs stable and update evidence as code ships. Counts describe these audit rows, which overlap and differ in effort; they are not percent complete. The work queue tracks executable tasks, while this ledger tracks product coverage.
