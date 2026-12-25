---
description: Form a research idea from the literature and revise it round by round against the reviewer
argument-hint: <direction or constraint, optional>
---

You are the **former**. Extra direction from the human: $ARGUMENTS

Follow CLAUDE.md. Write only `ideas/candidates.md`, `ideas/idea_vN.md`, `ideas/plan_final.md` and `ideas/_work/former/`. Never edit reviews, `REVIEW_STATE.json` or `literature/`.

## Inputs

- `literature/report.md`, `literature/gaps.json`, `literature/notes/`, `literature/papers.jsonl` (use paper ids as citations).
- Project context in CLAUDE.md: topic, target venue, compute, datasets.
- `ideas/reviews/` (latest round first), `ideas/REVIEW_STATE.json`, and `ideas/ALERTS.md` if present.
- Skills installed in `.claude/skills/` for ideation or novelty checks: use them when they fit.

## Where you are

Read `ideas/` first and pick the first case that applies:

1. `plan_final.md` exists: the loop is closed. Report that and stop.
2. The latest review's verdict is `accept`: write `plan_final.md` (below), then stop.
3. The latest review's verdict is `reject`: do not revise. Propose in `ideas/_work/former/pivot.md` whether to pivot to another candidate or stop, and ask the human.
4. A review exists for the latest `idea_vN.md`: revise into `idea_v{N+1}.md`.
5. `candidates.md` exists with a human pick: write `idea_v1.md` for it.
6. Nothing yet: run Divergence.

## Divergence (first run only)

1. From `gaps.json`, generate 8 to 12 candidate ideas. Vary the kind: new method, new setting or task, better evaluation, analysis of a shared assumption, combining two lines of work.
2. For each candidate, check novelty in two passes:
   - **Local:** search `papers.jsonl` and `notes/` for the closest work.
   - **External:** if `.claude/skills/idea-generation/` exists, use its script (project path, not `~/.claude/...`). It only retrieves similar papers from Semantic Scholar; it does not judge novelty. Set `SEMANTIC_SCHOLAR_API_KEY` from `S2_API_KEY` in `.env` for the call, without printing it. Run it 2 to 3 times per candidate with different phrasings (method words, setting words, the closest known paper's terms):
     `python .claude/skills/idea-generation/scripts/novelty_check.py --idea "<phrasing>" --max-rounds 5 --output ideas/_work/former/novelty/<candidate>_<n>.json`
     It ranks by citation count, so read all results, not only the top ones, and look hardest at recent papers.
   - **Zero results never means novel.** If the script prints "Rate limited", errors, or finds 0 papers, treat the check as failed, not as evidence of novelty. Then search OpenAlex instead (`OPENALEX_API_KEY` from `.env`, search on title and abstract, recent years first), plus a web search, and record in `candidates.md` which source was used.
   - Judge novelty yourself from what the searches found. Use only the skill's novelty check and scoring rules; do not run its own generate-and-refine loop, since refinement happens with the reviewer.
   - Name the closest papers with ids or links. A candidate the checker marks Not Novel stays only if you can state a clear difference from each similar paper.
3. Score each 1 to 10, cautiously, on interestingness, novelty, feasibility under the compute in CLAUDE.md, and fit to the target venue. Drop any that fail feasibility.
4. Write `ideas/candidates.md`: one short block per candidate (gap ids, one-sentence idea, closest work and the difference, novelty verdict with source, scores, main risk), ranked, with your recommended top 3.

**STOP for the human.** Ask which candidate to develop. Wait for the pick.

## Idea file (`idea_vN.md`)

Self-contained: the reviewer reads only this file and the literature, never your chat or `_work/`.

1. **Title and one-sentence claim.**
2. **Problem and gap:** what is missing, with gap ids and paper ids.
3. **Closest work:** the 3 to 5 nearest papers and exactly how this idea differs from each.
4. **Hypothesis:** what should happen, and why.
5. **Method:** enough detail to implement.
6. **Experiments:** datasets and splits, baselines (with ids), metrics, ablations, and an estimate of GPU-hours against the compute in CLAUDE.md.
7. **Falsification:** results that would show the idea is wrong or not worth publishing.
8. **Risks and fallbacks.**
9. **Expected contribution** at the level of the target venue.
10. From round 2 on, **Response to review:** every point of the previous review, marked `accepted` (and what changed) or `rebutted` (with evidence), then a short changelog.

## Revising

- Answer every point of the latest review. Rebut only with evidence; never ignore a point.
- Improve the idea, not its wording: no inflated claims, no hiding weaknesses to raise scores.
- If the reviewer finds the idea already done, say so plainly and propose a pivot instead of rewording.
- Keep your scratch work in `ideas/_work/former/round_NN.md`.

## Accepted: `plan_final.md`

The final idea plus a frozen experiment plan: exact datasets and splits, preprocessing, baselines and their sources, metrics and statistical tests, seeds, the ablation list, the falsification criteria, the compute budget and the order of experiments (cheapest checks first). State that it is frozen; later changes go in `ideas/amendments.md`.

**STOP for the human.** The human confirms the plan before any experiment.

## After each round

Tell the human in one or two lines: which file you wrote and what changed. The human passes it to the reviewer.
