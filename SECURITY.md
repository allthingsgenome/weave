# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Weave—especially a sandbox escape, Zone 1/Zone 2 boundary bypass, validation/test leakage vector, credential exposure, or ledger tampering bypass—please report it responsibly rather than opening a public issue:

- Use GitHub Security Advisories ("Report a vulnerability") on `https://github.com/allthingsgenome/weave/security/advisories/new`, or contact the maintainer (`@allthingsgenome`) privately.
- Please include reproduction steps, affected version/commit, and the relevant isolation tier (`tier_a_strict` vs. `tier_b_external_oauth`).

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Security Architecture & Boundaries

Weave enforces experimental integrity and host isolation across three OS/host zones:

- **Zone 1 (Trusted Host):** Owns `lab.db`, `policy.json`, `policy.sha256`, `ledger.jsonl`, `sealed/` validation/test labels, Zone 1 `git` repositories (`git/` / `git_meta.json`), compute leases, egress proxy, `HostLlmRelay`, and blinded scoring (`_grade_worker` launched with `python -I` in a scrubbed environment).
- **Zone 2 (Untrusted Agent Sandbox):** Runs inside `bubblewrap` (`--unshare-all`) or `Apptainer` (`--containall --no-home --no-mount tmp`) with private `/tmp`, read-only overmounted `/workspace/.git` (`--ro-bind /dev/null /workspace/.git`), and no direct network or Zone 1 secret access.
- **Zone 3 (Blinded Evaluation):** Executes `predict.py` inside an isolated sandbox or remote evaluation environment against unlabeled sealed inputs—without exposing labels or ground-truth files to Zone 2—before Zone 1 validates and scores the resulting predictions via `python -I` (`_grade_worker`).

### Isolation Tiers

- `tier_a_strict` (`freehand_api`, `freehand`, and relay-backed `claude` / `codex`): Full clean-room container isolation where API credentials never enter Zone 2. `freehand_api` calls LLM providers directly from Zone 1 while running every shell command inside the Zone 2 sandbox, whereas Tier A CLI harnesses (`freehand` and relay-backed `claude` / `codex`) run inside the Zone 2 sandbox and route LLM traffic through `HostLlmRelay`.
- `tier_b_external_oauth` (`agy`, and OAuth-backed `claude` / `codex`): Wraps external OAuth CLI harnesses on the host with allowlisted environment variables and read-only staged briefs/docs. Per-harness write/read restrictions depend on upstream CLI support: `agy` applies generated Zone 1 and user-customization read/write-deny rules, `codex` runs under `--sandbox workspace-write` scoped to the worktree, and `claude` relies on Tier B deny rules and host CLI permission settings. Host-loaded CLI startup hooks/plugins cannot be fully suppressed without upstream CLI support; use `tier_a_strict` when strict clean-room isolation is required.
