# Engramer pull request

<!-- Mark project-specific checks N/A with a reason when they do not apply. Open as Draft if required evidence is missing. Maintainers decide merge readiness; this template is not an enforcement mechanism. -->

## Summary / 概要

<!-- Explain what changed, why, and what is out of scope. Link a related issue if one exists. -->
- Change and motivation:
- Related issue (if any):
- Compatibility or migration impact (or N/A):

## Verification / 検証

- Commands and environment (OS, Python, dependencies, device/dtype where relevant):
- Results (passed, failed, or not run; link logs if available):
- Regression test: expected behavior, before/after result, and an unchanged control:

## Required checks / 必須

- [ ] This PR addresses one concern; unrelated refactors and generated artifacts are excluded.
- [ ] Public APIs, defaults, and saved formats are preserved, or breaking changes and a migration path are documented.
- [ ] New third-party code, dependencies, data, and models have documented provenance and compatible terms; no secrets, personal data, or private weights/logs are included.
- [ ] Tests I did not run, failures, and known limitations are stated. I reviewed and can explain all submitted changes, including AI-assisted changes.

## Benchmark claims / 性能を主張する場合のみ

<!-- If none, write N/A. A synthetic test is not evidence of real-model quality. -->
- Base and changed revisions; model/data revisions; split, seeds, and run count:
- Exact command, hardware/software, dtype, batch/length, metric and denominator:
- Before → after with raw results, variation, and regressions:
- Measurement scope (what was included/excluded):
- [ ] Settings and budgets match, or differences are disclosed. Evaluation examples were not used to tune the change. No cherry-picking, hidden failures, or post-hoc metric changes.

## Engramer-specific checks / 該当項目のみ

- [ ] Retrieval/gating: report positive recall and false accepts on unrelated, ambiguous, and same-ID/wrong-attribute examples. Keep calibration and evaluation separate; show the correction is skipped on a miss.
- [ ] SQLite/SafeTensors: test save → reopen → equivalent predictions. For write changes, check failed/duplicate writes, WAL reopen where applicable, and preservation of existing data.
- [ ] HF/PEFT or hooks: report tested model revisions. Check frozen base weights, state reset across requests, and generation with the adapter disabled. For LoRA export, test target prompts and unrelated inputs on the reloaded adapter.
- Offline regression suite: `python -m pip install -e '.[test]'`, then `python -m pytest -q`.

## Maintenance ownership / 保守の同意・引き継ぎ

<!-- Required for runtime code, persistent formats, or new dependencies. For docs-only changes, state N/A and why. Choose one option. Do not name someone who has not agreed. -->

- [ ] I agree to maintain the code changed by this PR within the scope and period below.
- [ ] I cannot commit to ongoing maintenance. The proposed maintainer must confirm ownership in this PR before it is ready to merge.

- Owner (GitHub handle) and confirmation (this checkbox if you own it, or link to their confirmation):
- Scope (e.g., regression triage, bug fixes, compatibility updates):
- Support period or review date, and any exclusions:
- Handoff (tests, reproduction steps, and rollback/migration notes if relevant):

<!-- No indefinite support or guaranteed response time is implied. If no one has agreed to own an applicable change, keep the PR as Draft or do not merge it. -->

## Rollout / マージ前の確認

- Remaining blockers, risks, or rollback plan (or N/A):
