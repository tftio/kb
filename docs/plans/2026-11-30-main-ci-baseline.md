---
plan_format_version: 2
plan_id: PLAN-20261130-main-ci-baseline
title: Repair kb main branch CI
status: implemented
created_at: 2026-11-30
updated_at: 2026-11-30
owner: tftio
agent_generated: true
agent_model: codex
agent_date: 2026-11-30
source:
  type: manual
  url: null
  external_id: null
  imported_at: null
bug:
  summary: Main branch CI fails and blocks dependency pull requests.
  severity: high
  affected_area: CI baseline
  user_impact: Dependency updates cannot pass required checks.
execution:
  requires_operator_approval_before_implementation: false
  requires_plan_updates_during_execution: true
  task_graph_status: complete
project: null
---

# ADR: Repair kb main branch CI

## Problem Statement

The main branch CI gate fails before pending dependency updates can be assessed against a passing baseline.

## Source Material

### Ticket

No ticket was provided.

### Discussion Summary

The operator requested an audit of repositories under /Users/jfb/Projects, then directed that main branches be fixed first. No ticket discussion exists.

## Context

The November 30 audit found a failing GitHub Actions main branch run. This worktree starts from freshly fetched origin/main rather than a dependency update branch. Repair the gix reference lookup integration, obsolete cargo-deny configuration, and any baseline dependency policy failure.

## Constraints

Preserve repository invariants, existing tests, coverage floors, signing requirements, and unrelated work. Read affected files before editing. Keep all generated files on LF endings.

## Non-Goals

Do not merge dependency update PRs, change release versions, deploy, or weaken quality gates. Do not publish or push without explicit approval.

## Decision

Repair the gix reference lookup integration, obsolete cargo-deny configuration, and any baseline dependency policy failure. Run the repository CI gate locally, inspect the diff, and report any remaining failure. Stop for operator guidance if a correction requires an unapproved behavior or policy decision.

## Alternatives Considered

Rerunning existing failures would leave deterministic defects unchanged. Disabling checks or lowering coverage would not satisfy the repository invariants. Both alternatives are rejected.

## Consequences

The local changes can establish a passing baseline. GitHub main remains unchanged until the operator approves publication and integration. Platform-specific verification may still require hosted CI.

## Operator Guidance Log

Append-only. Record guidance changes here without deleting earlier entries.

## Decision Log

Append-only. Record decisions affecting behavior or scope here.

### 2026-11-30 — operator publication approval

The operator authorized committing, pushing, and opening a pull request for this baseline repair. Create a signed commit on fix/main-ci-baseline, push it to the existing tftio/kb SSH remote, and open a pull request against main. Merging is not authorized.

# Task Graph


<!-- TASK_GRAPH:BEGIN -->
```yaml
tasks:
  - id: T001
    title: Repair and verify the baseline gate
    status: done
    depends_on: []
    owner: codex
    description: Repair the gix reference lookup integration, obsolete cargo-deny configuration, and any baseline dependency policy failure.
    work_items:
      - Inspect the affected source and CI configuration.
      - Apply the smallest baseline corrections and regression coverage.
      - Run the existing CI gate and inspect the resulting diff.
    invariants:
      - Preserve behavior except for confirmed baseline defects.
      - Preserve all quality checks and coverage floors.
      - Do not publish changes without explicit operator approval.
    acceptance_checks:
      - mise run ci passes or each remaining blocker is recorded.
      - git diff --check passes and the diff contains only baseline repairs.
    completion_evidence: "Local mise run ci passed on macOS with 904 Rust tests passed and 9 existing skipped tests, all Python checks passed, and 94.06% line coverage. git diff --check passed. Corrected gix lookup, Clippy findings, cargo-deny configuration, and only sha2 0.11.2 to 0.11.3 in the lockfile; added storage failure regression coverage. Files touched: Cargo.lock, deny.toml, src/canonical.rs, src/embedding.rs, src/mcp_http.rs, src/mcp_stdio.rs, src/mu.rs, src/record.rs, src/rerank.rs, src/storage.rs, src/store.rs, tests/corpus.rs, tests/embedding.rs, tests/fsck.rs, tests/generate.rs, tests/generate_cli.rs, tests/index.rs, tests/mail_index.rs, tests/mail_index_cli.rs, tests/maildir.rs, tests/mcp_read_tools.rs, tests/mcp_write_tools.rs, tests/message.rs, tests/record.rs, tests/retrieval.rs, tests/search_cli.rs, tests/store.rs, tests/v10_phase.rs, tests/write_embed_cli.rs, docs/plans/2026-11-30-main-ci-baseline.md. No commit, push, PR, or merge was performed; hosted CI remains unverified."
```
<!-- TASK_GRAPH:END -->

# Task Details

## T001 — Repair and verify the baseline gate

Status: `done`

Depends on: none

### Description

Repair the gix reference lookup integration, obsolete cargo-deny configuration, and any baseline dependency policy failure.

### Work Items

- Inspect the affected source and CI configuration.
- Apply the smallest baseline corrections and regression coverage.
- Run the existing CI gate and inspect the resulting diff.

### Invariants

- Preserve behavior except for confirmed baseline defects.
- Preserve all quality checks and coverage floors.
- Do not publish changes without explicit operator approval.

### Acceptance Checks

- mise run ci passes or each remaining blocker is recorded.
- git diff --check passes and the diff contains only baseline repairs.

### Completion Evidence

Local mise run ci passed on macOS with 904 Rust tests passed and 9 existing skipped tests, all Python checks passed, and 94.06% line coverage. git diff --check passed. Corrected gix lookup, Clippy findings, cargo-deny configuration, and only sha2 0.11.2 to 0.11.3 in the lockfile; added storage failure regression coverage. Files touched: Cargo.lock, deny.toml, src/canonical.rs, src/embedding.rs, src/mcp_http.rs, src/mcp_stdio.rs, src/mu.rs, src/record.rs, src/rerank.rs, src/storage.rs, src/store.rs, tests/corpus.rs, tests/embedding.rs, tests/fsck.rs, tests/generate.rs, tests/generate_cli.rs, tests/index.rs, tests/mail_index.rs, tests/mail_index_cli.rs, tests/maildir.rs, tests/mcp_read_tools.rs, tests/mcp_write_tools.rs, tests/message.rs, tests/record.rs, tests/retrieval.rs, tests/search_cli.rs, tests/store.rs, tests/v10_phase.rs, tests/write_embed_cli.rs, docs/plans/2026-11-30-main-ci-baseline.md. No commit, push, PR, or merge was performed; hosted CI remains unverified.

# Execution Protocol

Read the full plan and verify dependencies are done before starting. Set a task to in_progress and update updated_at when starting. Update the plan when context, approach, or graph changes. When guidance is needed, append an Operator Guidance Log entry, mark the task blocked, and do not guess about behavior, security, or scope. On completion, verify invariants, run acceptance checks, append completion evidence naming the files touched, mark the task done, and update updated_at and any affected ADR sections. Logs and completion evidence are append-only; supersede rather than delete.
