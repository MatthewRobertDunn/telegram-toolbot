---
name: Test Suite Audit and Reduction
description: Audit a large test suite, identify low-value/redundant/brittle tests, and reduce the suite to a small set of high-value tests while measuring coverage before and after. Use when the user asks to review, audit, trim, or reduce tests.
---

# Test Suite Audit and Reduction

The project currently contains approximately 600 tests. I want to conduct a thorough review of the test suite, identify low-value tests, and reduce the suite to the smallest set of high-value unit tests without sacrificing meaningful coverage.

Clean git worktrees and branches before starting (They can all be deleted)

Prefer a high number of subagents if possible (Up to 16)

## Objectives

1. **Audit the existing tests.** Review the entire test suite and identify tests that are:
   - Redundant or duplicating coverage provided by other tests.
   - Anaemic, providing little meaningful assurance.
   - Testing implementation details rather than observable behaviour.
   - Overly trivial or testing behaviour already guaranteed by the language, framework, or libraries.
   - Poorly structured, brittle, or offering little value relative to their maintenance cost.

2. **Remove low-value tests.** Delete redundant and low-value tests while preserving tests that protect important business logic, edge cases, error handling, and critical application behaviour.

3. **Preserve meaningful coverage.** The goal is not simply to reduce the test count. Prioritise test quality and the value each test provides. Do not remove tests solely to achieve a lower number.

4. **Measure test coverage.** Run the project's existing coverage tooling and record:
   - Baseline test coverage before making changes.
   - Final test coverage after all changes.
   - The percentage-point difference.
   - Any significant changes in coverage across important modules.

   Use the same coverage tooling and configuration for both measurements to ensure a fair comparison.

## Git Workflow

- Create a dedicated branch for this work before making changes.
- Keep all changes isolated to this branch.
- Commit changes at sensible milestones if appropriate.
- Do not merge into the main branch unless explicitly instructed.

## Worker Isolation and Subagent Strategy

**Use the `worktree-isolation` skill** and follow its instructions throughout the task.

Delegate the majority of the test auditing and implementation work to subagents. Your primary responsibility should be orchestration, architectural oversight, reviewing results, resolving conflicts, and integrating completed work.

Use the `freellmapi/auto:smart#high` model for the main agent and all subagents.

You may use up to 16 subagents, or more if there is a clear benefit. Parallelise work where possible, but avoid having multiple agents modify the same files or test areas simultaneously.

Suggested responsibilities:

- **Coordinator:** Own the overall plan, establish checkpoints, review findings, and manage integration.
- **Audit workers:** Independently inspect assigned test suites or modules and identify redundant and low-value tests.
- **Implementation workers:** Remove or consolidate approved low-value tests within their assigned areas.
- **Review workers:** Independently review proposed deletions and check that important behavioural coverage is preserved.
- **Coverage reviewer:** Compare baseline and final coverage and investigate significant regressions.

Assign clear ownership of files or modules to prevent conflicting changes.

## Execution Plan and Checkpoints

This is a substantial task. Break it into manageable phases, establish clear goals, and verify each phase before proceeding.

### Phase 1: Preparation and baseline
- Read the `worktree-isolation` skill instructions.
- Inspect the project structure, test framework, and existing test conventions.
- Create the dedicated Git branch.
- Run the full existing test suite.
- Capture baseline test coverage.
- Record the current test count and any existing failures.

**Checkpoint:** A clean baseline report is available.

### Phase 2: Test audit
- Divide the test suite into logical, independently owned areas.
- Have subagents inspect their assigned areas.
- Identify redundant, anaemic, brittle, and low-value tests.
- Produce a concise report explaining which tests should be removed and why.
- Have findings reviewed before making destructive changes.

**Checkpoint:** An agreed list of proposed test removals and consolidations.

### Phase 3: Test reduction
- Delegate removal and consolidation work to the appropriate agents.
- Preserve high-value behavioural and edge-case coverage.
- Avoid changing application code unless necessary to maintain or improve test quality.
- Ensure agents do not overlap on file ownership.
- Run relevant tests after each batch of changes.

**Checkpoint:** All proposed changes have been implemented and independently reviewed.

### Phase 4: Verification
- Run the complete test suite.
- Recalculate test coverage using the same configuration as the baseline.
- Compare before-and-after results.
- Investigate unexpected coverage drops, test failures, or missing behavioural coverage.
- Fix any issues introduced by the changes.

**Checkpoint:** All tests pass and coverage changes are understood and justified.

### Phase 5: Final review and reporting
- Review the complete Git diff.
- Check for accidental application-code changes or unrelated modifications.
- Verify that no valuable tests were removed.
- Ensure the branch contains all intended changes.

## Final Report

Provide a summary containing:

| Metric | Before | After |
|---|---:|---:|
| Total test count | | |
| Test coverage | | |
| Test failures | | |

Also include:

- Number of tests removed.
- Number of tests consolidated or rewritten.
- Main categories of redundant or low-value tests identified.
- Any notable coverage increases or decreases.
- Important areas where coverage was preserved.
- Any remaining concerns or recommendations.
- Git branch name and commit references.

## Important Guidelines

- Quality matters more than test count.
- Do not blindly delete tests based on their apparent simplicity.
- Do not sacrifice meaningful behavioural coverage for a smaller test suite.
- Prefer a smaller number of well-designed, high-value tests over large numbers of repetitive tests.
- Treat coverage percentage as a useful indicator, not the sole measure of test quality.
- Do not hide coverage regressions or existing test failures.
- Keep the work incremental, reviewable, and isolated.

**The desired outcome is a leaner, more maintainable test suite in which every remaining test provides meaningful confidence in the correctness of the application.**
