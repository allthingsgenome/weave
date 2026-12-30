# Local Multi-GPU Compute Connector (`local_gpu`)

Runs sandboxed GPU training and evaluation jobs directly on the local host with exclusive per-GPU slot locking across concurrent branches and campaigns (`0.00` burn rate) and parallel replay fan-out (`supports_parallel_replay = true`).

## GPU Discovery & Shape Requests

- **Hardware Discovery:** Automatically detects local NVIDIA GPUs via `nvidia-smi` (`index`, `name`, `memory.total`, `uuid`) and normalizes shapes (`H100`, `H200`, `A100`, `L40S`, `L4`, `T4`, `V100`, `RTX4090`, etc.).
- **Pinning & Overrides (`WEAVE_LOCAL_GPUS`):** Operators may pin a GPU subset or override discovery via `WEAVE_LOCAL_GPUS=index:name[:vram_mib[:uuid]],...` (for example `0:L4:24576,1:L4:24576` or `0:H100:81920,1:A100:81920`).
- **Single- and Multi-GPU Selection:**
  - Omit `--gpu` to allocate 1 free GPU of any discovered shape.
  - Pass a single shape (`--gpu L4`, `--gpu H100`) to reserve 1 matching free GPU.
  - Pass a count (`--gpu 2xL4`, `--gpu L4:2`, `--gpu 2xH100`, `--gpu H100:2`) to atomically reserve `N` distinct free GPUs of that shape (all-or-nothing: if fewer than `N` are free, no slots are held and the request waits politely for capacity).

```bash
weave exec --backend local_gpu -- python train.py
weave exec --backend local_gpu --gpu L4 --detach -- python train.py
weave exec --backend local_gpu --gpu 2xL4 -- torchrun --nproc_per_node=2 train.py
weave eval --backend local_gpu --checkpoint remote:/workspace/ckpt
```

## Exclusive Slot Locking & OS Isolation

- **Cross-Process Mutual Exclusion:** Each GPU index is guarded by a non-blocking exclusive `fcntl.flock` lock under `<state_root>/gpu_locks/gpu_<idx>.lock` (`0o600`, symlink-free; override `<state_root>` via `WEAVE_LOCAL_GPU_STATE_ROOT`, default `$WEAVE_HOME/local_gpu`) plus in-process tracking. Two branches or separate campaigns on the same host never share a GPU, and crashed processes release locks automatically on exit.
- **Strict GPU Pinning:** Every job runs inside the configured OS sandbox (`bwrap` or `apptainer`) with `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` pinned to the lease's reserved GPU indices (job environment overrides are ignored). Under `bwrap`, only the reserved `/dev/nvidia<idx>` and shared NVIDIA control nodes are mounted via `--dev-bind`; under `apptainer`, `--nv` exposes host CUDA driver libraries while pinning visibility via `APPTAINERENV_*`.
- **Workspace & Secret Hygiene:** Each lease receives a private `0o700` workspace; host `WEAVE_*` secrets are scrubbed before execution; symlinks and path traversal are rejected in `stage_in` and `stage_out`.
- **Isolated Blinded Eval & Cleanup:** `clean_remote_pgids`, `prepare_isolated_eval_dir`, and `remove_remote_dir` stop lingering GPU training processes before blinded evaluation, enforce offline `--network=none` with `/workspace` mounted read-only during eval, and remove temporary `0o700` evaluation directories on completion. `terminate()` kills active job process groups before releasing GPU locks so waiting jobs never collide with exiting VRAM allocations.
