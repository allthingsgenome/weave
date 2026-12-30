# SSH Compute Connector (`ssh`)

Runs remote GPU/CPU jobs over OpenSSH (`SshTarget`) with multiplexed `ControlMaster` connections, resumable `rsync`, and detached supervision.

## Transport & Lifecycle

- **Configuration:** Configured via `WEAVE_SSH_HOST` (required), optional `WEAVE_SSH_USER`, `WEAVE_SSH_PORT` (default `22`), `WEAVE_SSH_IDENTITY_FILE`, `WEAVE_SSH_CONTROL_DIR` (default `$WEAVE_HOME/ssh_ctrl`), `WEAVE_SSH_CONNECT_TIMEOUT_S` (default `15`), and `WEAVE_SSH_REMOTE_ROOT`. When `WEAVE_SSH_REMOTE_ROOT` is unset, Weave defaults to a user-private `~/.weave_remote` directory (`0o700`) resolved on the remote host to avoid multi-user `/tmp` collisions.
- **Connection Multiplexing:** All `ssh` and `rsync` commands pass `-o ControlMaster=auto`, `-o ControlPersist=120`, `-o ServerAliveInterval=30`, `-o BatchMode=yes`, plus configured port and identity key.
- **Process-Group Cleanup:** Host `ssh` and `rsync` calls run via `ProcessRegistry` (`Popen(start_new_session=True)`). `terminate()` kills lingering remote PGIDs and exits the `ControlMaster` socket.

## Staging, Detached Supervision & Checkpoint Mirroring

- **Resumable Sync:** `stage_in` and `stage_out` run `rsync -az -s --partial`, reject symlinks before and after transfer, verify full-tree SHA-256 into staging before atomic swap, and reuse `<remote_root>/.weave_cache/datasets/<sha256>` on `cache_sha256` hits.
- **Detached Execution:** `submit()` launches `supervisor.py --daemon` (`os.setsid()`, `state.json`, flushed `job.log`) so transient network drops do not interrupt training.
- **Atomic Checkpoints:** Write checkpoints via `.tmp`/`.part` then `os.replace()`. Periodic `CheckpointMirrorWorker` syncs ignore temp files and keep `K=2` verified local snapshots.
- **Remote Blinded Eval:** `clean_remote_pgids`, `prepare_isolated_eval_dir`, and `remove_remote_dir` isolate remote evaluation inputs and scrub lingering worker processes.
