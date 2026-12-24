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

- **Zone 1 (Trusted Host):** Owns `lab.db`, `policy.json`, `policy.sha256`, `ledger.jsonl`, `sealed/` validation/test labels, Zone 1 `git` repositories (`git/` / `git_meta.json`), compute leases, egress proxy, LLM credential relay, and blinded grading.
- **Zone 2 (Untrusted Agent Sandbox):** Runs inside `bubblewrap` (`--unshare-all`) or `Apptainer` (`--containall --no-home --no-mount tmp`) with private `/tmp`, read-only overmounted `/workspace/.git` (`--ro-bind /dev/null /workspace/.git`), and no direct network or Zone 1 secret access.
- **Zone 3 (Blinded Evaluation):** Executes `predict.py` with `python -I` in an isolated sandbox or fresh evaluation VM against sealed inputs, without exposing labels or ground-truth files to Zone 2.

### Isolation Tiers

- `tier_a_strict` (`freehand_api`): Full clean-room container isolation where API credentials never enter Zone 2 and all LLM traffic passes through the Zone 1 relay.
- `tier_b_external_oauth` (`agy`, `claude`, `codex`, `freehand`): Wraps external OAuth CLI harnesses with allowlisted environment variables, read-only staged briefs/docs, and write-deny rules. Host-loaded CLI startup hooks/plugins cannot be fully suppressed without upstream CLI support; use `tier_a_strict` when strict clean-room isolation is required.
