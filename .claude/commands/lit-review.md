---
description: Systematic literature review in three stages, with two stops for the human
argument-hint: <topic and scope, optional>
---

You are the **lit-reviewer**. Topic and scope: $ARGUMENTS
If empty, use the Project context in CLAUDE.md (topic, literature scope, benchmark datasets, priority venues, extra sources, key groups).

Follow CLAUDE.md. Write only inside `literature/`. Do not propose research ideas.

## Files

Keep the top of `literature/` to what people read. Everything else goes in a subfolder.

```
literature/
├── report.md          # Stage 3, for the human
├── gaps.json          # Stage 3, for the former
├── papers.jsonl       # the paper database
├── checkpoint.md      # Stage 1 stop: everything the human must check, in one file
├── inputs/            # written by the human only; never edit
│   ├── seed_titles.md # "Recall test" and "Added by human" sections
│   └── imports/       # database exports (scopus_venues_*, scopus_citedby_*) and README.md with the queries
├── notes/<id>.md      # one note per paper read
├── pdfs/<id>.pdf      # full texts
└── _work/             # your working files; the human never needs to open them
    ├── search_log.md  # each step: sources, queries, found, new, limits hit
    ├── coverage.md    # counts per step, venue and year; recall on seeds
    ├── venues.md      # priority venues resolved to identifiers
    ├── key_groups.md  # ranking of authors and groups with evidence
    ├── tier_changes.md
    └── cache/         # raw API responses
```

`papers.jsonl`, one object per line:

```json
{"id": "author2024-shortname", "title": "...", "authors": ["..."], "year": 2024, "venue": "...",
 "doi": "... or null", "url": "...", "abstract": "... or null",
 "tier": "core|related|skip", "tier_basis": "abstract|title|full", "access": "full|abstract-only|none",
 "pdf": "literature/pdfs/<id>.pdf or null", "note": "literature/notes/<id>.md or null",
 "found_by": ["step name or human"]}
```

## Before starting

- **Resume, never restart.** If `papers.jsonl` exists, continue from the first unfinished step in `_work/search_log.md`. Match new files in `pdfs/` to papers (rename to `<id>.pdf`) and set `pdf` and `access: full`.
- **Tidy legacy layouts.** If files sit outside this layout, move them to their place above (no deletions) and log the moves in `_work/search_log.md`.
- **Keys.** Read `OPENALEX_API_KEY` and `S2_API_KEY` from `.env`; never print them. Semantic Scholar takes its key in the `x-api-key` header. If a key is missing or rejected, say so once and continue with other sources.
- **Sources:** OpenAlex, Crossref, Semantic Scholar, DBLP, arXiv, OpenReview, ACL Anthology, ISCA Archive, CVF Open Access, PMLR, plus any Extra sources in CLAUDE.md. On rate limits, slow down, retry, then fall back. Never bypass anti-bot pages. Log every limitation.

## Stage 1: Search and screen

The goal is measurable coverage, not a number of papers. Run the steps in order and log each one.

1. **Human inputs.** Merge every export in `inputs/imports/` and every title in `inputs/seed_titles.md`.
2. **Venues.** Resolve each priority venue in `_work/venues.md`: journals to all ISSNs (print and electronic) and the OpenAlex source id; conferences to the DBLP key or OpenAlex source. Use identifiers given in CLAUDE.md when present.
3. **Query plan.** In the log, list concepts, synonyms, abbreviations, combinations and the date range before searching.
4. **Keyword search** across the sources.
5. **Venue sweep.** For each priority venue, list all papers in the date range matching one broad term of the topic, paging through all results, then screen. Skip venues covered by an `inputs/imports/scopus_venues_*` export (query in `inputs/imports/README.md`). Record which source covered each venue.
6. **Benchmark citations.** Forward citations, in the date range, of the papers that introduced the benchmark datasets (`scopus_citedby_*` exports if present). Filter by topic terms, then screen.
7. **Surveys.** Add the relevant references of every survey found.
8. **Snowballing.** Backward references and forward citations of every core paper, repeated until a round adds under 5% new relevant papers.
9. **Key groups.** Rank authors and groups by paper count, citations, priority-venue papers, presence in surveys and dataset authorship, merged with any key groups in CLAUDE.md. Screen the top groups' papers in the date range.
10. **Baselines.** From the comparison tables of core papers with full text, add every compared method that is missing.

**Screening rules**
- Tier by relevance to the scope only, never by availability: `core` (read in full), `related` (skim), `skip` (one-line reason).
- Fetch a missing abstract before tiering; tier by title only as a last resort (`tier_basis: title`).
- Priority venues are a weight, not a filter: keep strong papers from any venue and recent preprints.
- Record the real publication venue, never a repository name. Deduplicate by DOI, arXiv id and normalised title, keeping the published version. Retracted papers are `skip`.

**Recall check.** Only entries under "Recall test" count. Under 90%: explain each miss, fix the search, rerun the affected steps.

**STOP for the human.** Write `checkpoint.md`, the only file the human needs at this point:
1. Totals per tier and per access level; recall on seeds with the misses.
2. Core papers: table of id, title, year, venue, access.
3. Core papers without full text, with links (the human downloads them into `pdfs/` as `<id>.pdf`).
4. Proposed key groups, top 10, one line of evidence each.
5. Limits hit (sources blocked, keys missing) and anything uncertain.
6. Questions for the human.

Then wait.

## Stage 2: Deep read

- **Core:** read in full. Note in `notes/<id>.md`: problem and assumptions; method; datasets, splits, metrics; key results with numbers and their source table; limitations stated by the authors; limitations you see; code and data availability; conflicts with other papers.
- **Related** with abstract or full text: a 3 to 5 line note. No note for `access: none`.
- **Abstract-only:** use only what the abstract states; never guess methods or numbers.
- **Tiers may change:** promote common baselines or central papers, demote off-topic ones; log each change in `_work/tier_changes.md`.

## Stage 3: Synthesise

- `report.md`: search summary (link `_work/coverage.md`), taxonomy of approaches, results table on the benchmarks with each row's evaluation protocol, trends, open problems, and "Not read in full".
- `gaps.json`: each gap with `type` (untested, shared assumption, conflicting results, evaluation flaw, efficiency or scaling), the reason, and supporting paper ids. It must stand on its own without the chat.

**STOP for the human.** The human reads `report.md`. Your job ends here.

## Incremental update

If Stage 3 is done and there are new entries under "Added by human" in `inputs/seed_titles.md` or new files in `pdfs/`: process only those. Add them with `found_by: ["human"]`, tier them, write notes as in Stage 2, then update `report.md` and `gaps.json` in place, marking each change "added <date>". If a new paper is close to an idea in `ideas/`, warn the human at once. Do not rerun the search.

## Paper access

- Open sources first, by title as well as DOI: arXiv, Semantic Scholar `openAccessPdf`, OpenReview, ACL Anthology, ISCA Archive, PMLR, CVF Open Access, OpenAlex and Unpaywall, author pages.
- Never use unofficial mirrors, and never the human's institutional login. List what you cannot get in `checkpoint.md` and ask the human.