---
name: Code Comment Audit and Cleanup
description: Audit every comment in the codebase, removing or rewriting low-value, stale, history-based, and redundant comments so only accurate, concise, useful comments remain. Use when the user asks to review, audit, or clean up code comments.
---

# Code Comment Audit and Cleanup

The project contains comments of uneven quality. I want a thorough review of every comment in the codebase, with low-value and misleading comments removed or rewritten, so that the comments that remain are accurate, concise, and useful.

Clean git worktrees and branches before starting (They can all be deleted)

Prefer a high number of subagents if possible (Up to 16)

## Objectives

1. **Audit the existing comments.** Review comments across the whole codebase and identify those that are:
   - **History-based:** they contrast the current code with how it used to work ("now uses X instead of Y", "no longer does Z", "changed from...", "previously...", "refactored to...", "new:", "fixed:").
   - **About rejected alternatives:** they refer to an approach that was considered but never implemented ("we could have used X, but...", "instead of doing Y"). Only keep these if the rejected option is a trap a future maintainer is likely to fall into and the comment explains why it fails.
   - **Stale or inaccurate:** they no longer match what the code does.
   - **Redundant:** they restate what the code already says, such as `// increment counter` above `counter++`, or a comment that repeats a well-named function or variable.
   - **Verbose:** they use many lines or words where one short line would do.
   - **Low-value:** they add very little beyond what a competent reader gets from the code itself.
   - **Noise:** commented-out code, leftover debugging notes, narration of the editing process, or section banners that add nothing.
2. **Remove or rewrite.** Delete comments that fail the above. Where a comment points at something genuinely non-obvious, rewrite it to describe the code as it stands now, in as few words as possible. A comment should be written for a reader who has never seen any earlier version of the code.
3. **Preserve valuable comments.** Keep comments that explain why something is done, document non-obvious constraints, invariants, units, or edge cases, or warn about surprising behaviour. Also keep:
   - Public API docs and docstrings, unless they are inaccurate or pure restatement of the signature.
   - License headers and legal notices.
   - Tooling directives (`eslint-disable`, `type: ignore`, `noqa`, `pragma`, `#region`, shebangs, and similar).
   - TODO/FIXME comments that are still valid and specific. Remove ones that are vague or already done.
4. **Leave behaviour untouched.** This is a comment-only change. No code should be altered, reformatted, or reordered. If a comment reveals a real bug or a stale doc that needs a code change, note it in the report rather than fixing it.
5. **Measure the result.** Record before and after figures for the number of comments and the number of comment lines, in total and for the larger modules. Run the existing build, linter, type checker, and test suite before and after, and confirm they behave identically.

## Git Workflow

- Create a dedicated branch for this work before making changes.
- Keep all changes isolated to this branch.
- Commit changes at sensible milestones if appropriate.
- Do not merge into the main branch unless explicitly instructed.

## Worker Isolation and Subagent Strategy

**Use the `worktree-isolation` skill** and follow its instructions throughout the task.

Delegate the majority of the comment auditing and editing to subagents. Your primary responsibility is orchestration, setting the standard for what counts as a bad comment, reviewing results, resolving conflicts, and integrating completed work.

Use the `freellmapi/auto:smart#high` model for the main agent and all subagents.

You may use up to 16 subagents, or more if there is a clear benefit. Parallelise where possible, but never have two agents edit the same file.

Suggested responsibilities:

- **Coordinator:** Own the plan and the comment standard, set checkpoints, review findings, and manage integration.
- **Audit workers:** Inspect assigned directories or modules and list comments to remove or rewrite, with a short reason for each.
- **Implementation workers:** Apply the approved removals and rewrites within their assigned files.
- **Review workers:** Independently check the diffs. They should confirm that no code changed, that no valuable comment was lost, and that rewritten comments are accurate and concise.
- **Verification worker:** Run the build, linter, type checker, and tests, and confirm the diff touches comments only.

Assign clear file ownership to each worker to prevent conflicting changes.

## Execution Plan and Checkpoints

This is a substantial task. Work in phases and verify each one before moving on.

### Phase 1: Preparation and baseline

- Read the `worktree-isolation` skill instructions.
- Inspect the project structure, languages, and existing comment and docstring conventions.
- Create the dedicated Git branch.
- Run the build, linter, type checker, and full test suite, and record any existing failures.
- Count comments and comment lines for the baseline.

**Checkpoint:** A clean baseline report is available.

### Phase 2: Comment audit

- Divide the codebase into independently owned areas.
- Have subagents inspect their areas and flag comments for removal or rewrite, each with a one-line reason using the categories above.
- Produce a concise report of proposed changes, with a sample of borderline cases.
- Have the findings reviewed before any edits are made.

**Checkpoint:** An agreed list of comments to remove or rewrite.

### Phase 3: Cleanup

- Delegate the edits to the owning agents.
- Rewrite only where a comment carries real value. Otherwise delete it.
- Do not change code, formatting, or whitespace outside the comment itself.
- Run the linter and tests after each batch.

**Checkpoint:** All agreed changes are implemented and independently reviewed.

### Phase 4: Verification

- Run the build, linter, type checker, and full test suite, and compare with the baseline.
- Confirm the diff contains comment changes only. Where possible, check this mechanically, for example by stripping comments from the before and after versions and confirming the results are identical.
- Recount comments and comment lines.
- Fix any issues introduced by the changes.

**Checkpoint:** Everything passes as it did at baseline and the diff is comment-only.

### Phase 5: Final review and reporting

- Review the complete Git diff.
- Check for accidental code changes, formatting churn, or unrelated modifications.
- Spot-check that no valuable "why" comment, directive, or public doc was removed.
- Spot-check that remaining and rewritten comments describe the current code only.
- Ensure the branch contains all intended changes.

## Final Report

Provide a summary containing:

| Metric | Before | After |
| --- | --: | --: |
| Total comments |  |  |
| Comment lines |  |  |
| Build / lint / type check / test failures |  |  |

Also include:

- Number of comments removed and number rewritten.
- Main categories of bad comments found, with a few short examples of each.
- Any comments that exposed a likely bug or outdated documentation, left unfixed for follow-up.
- Any areas where you were unsure and left comments in place.
- Git branch name and commit references.

## Important Guidelines

- A comment should describe the code as it is now. It should never mention what the code used to be or what it might have been.
- Prefer no comment over a comment that restates the code.
- Prefer one short line over a paragraph.
- When in doubt about whether a comment explains something non-obvious, keep it and flag it in the report.
- Do not change code. Do not hide failures that existed before the work began.
- Keep the work incremental, reviewable, and isolated.

**The desired outcome is a codebase where every remaining comment is accurate, brief, and tells the reader something the code cannot.**
