# Course exercise inventory

This is a metadata release. Cite the upstream materials with [sources.bib](sources.bib) and retain the individual links in [manifest.csv](manifest.csv). The project citation is in [CITATION.cff](../CITATION.cff). The inventory includes course work, online judges, contest archives and programming practice. Use the source column to distinguish them.

## Reading the counts

The frozen [counts](counts.csv) show 9,420 original entries and 5,299 candidate families with a grading signal. Of these, 3,701 are on hold and 1,598 have conditional reuse terms. The latter include 553 with test files and 129 with at least three canonical checks. Of those 129, 23 have qualifying versions across all 16 tracks. We independently checked 98 cases across 10 tasks. The 416 review pairs still require adjudication before claiming semantic uniqueness. No model was trained or evaluated on this release.

* Each record describes one original index entry. A family groups language ports and matching exercises. Count distinct family IDs after applying a filter. Per-source counts may overlap.
* `signal` includes public online judge entries, Helsinki TMC IDs, CS50 check50 identifiers and local test files. An ID alone does not establish present access, a working harness or offline coverage.
* `hold` flags candidates with unresolved reuse terms or a no-derivatives restriction. `conditional` is the subset with an identified license permitting adaptation subject to its terms. These are preliminary source-level assessments. Review third-party material, course restrictions and attribution before use. No permission to submit batches to external graders is assumed.
* `local_tests` requires a nonempty prompt and test evidence on disk. For Exercism, every declared test path must exist and be nonempty. For Rustlings we look for Rust test functions. For Helsinki Haskell we match the exercise number in the corresponding test module. These are static checks. A complete run also needs the language-specific dependencies and a sandbox.
* `canonical3` and `canonical20` require at least 3 or 20 distinct property/input pairs with expected values in the Exercism canonical specification. Float, null and error cases are excluded, conflicting keys invalidate a set. Canonical cases can differ from a track's enabled tests. Inspect interface compatibility before scoring. `judge_examples` counts judge families with parseable public examples, which are insufficient for a correctness verdict.
* `original_difficulty` stays empty where no rating was collected. Numbers and stars retain their source scales. Topic, assignment order and language are separate. No cross-source difficulty normalization is implied.
* Homework bundles, ungraded textbook entries, compile-only exercises and unavailable statements do not qualify as automatic assessment evidence. In particular, the indexed total includes non-question records. Treat it as an inventory count only.

## Reproduction

Use Python 3.11+ with requests and beautifulsoup4. Run from this directory in a fresh working folder. All fetched files stay under ignored paths. No student submissions, secret tests or credentials are needed.

```sh
python inventory/fetch_index.py
python collect.py
python audit.py
python dedup.py
python check_cases.py
python shortlist.py
```

The source index is frozen under inventory/catalog. The fetch step checks hashes and reports drift. The archives are pinned by commit in archives.csv. Judge and course web pages may change. Compare the regenerated local/manifest.csv with this release, including page and text hashes. Local corpus.jsonl contains extracted statements and cases for audit only. It excludes unparsed textbook and bundle bodies. Keep raw materials private. Never execute untrusted submissions in the collector environment.

## Duplicate review

See merges.csv for the union operations. We group Exercism slugs, CodingBat function names, repeated CS50 ports and whitespace/case-normalized exact statements longer than 64 characters. AOJ also uses the long statement before examples. merge.json records additional reviewed families including Helsinki ports. The representative is a stable index key. A family may contain different signatures and grading contracts. Reuse the same family split across languages.

review.csv flags remaining equal normalized titles and pairs with token five-gram Jaccard similarity of at least 0.70 among representatives with extracted text. These are review candidates. Shared templates often change a single operator or constraint. Similarity alone does not trigger a merge. Cross-language paraphrases can still escape detection. Before claiming held-out generalization, check overlap with training and previous evaluation corpora separately.

## Attribution and scope

[Rights evidence](rights.json) links each source to license or review pages. For repositories see the LICENSE file at the pinned revision with the recorded SHA-256. Keep MIT notices. CC BY-SA requires attribution and share-alike for adaptations. CC BY-NC-SA adds a noncommercial condition. Do not distribute adapted material marked ND. External graders, solution code and linked content may carry separate terms. This repository contains links, identifiers, hashes, counts and analysis code. It does not relicense upstream materials.

check_cases.py independently computes outputs for ten Exercism specifications. smoke.json reports the tested subset. Its Unicode reversal groups combining marks for the covered examples. It is not a general grapheme segmenter. The audit does not run vendor tests, score generated code or certify every test suite.
