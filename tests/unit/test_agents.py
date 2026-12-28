from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from weave.agents import (
    AGENT_ENTRY_POINT_GROUP,
    AgentAdapter,
    AgentCapabilities,
    AgentContext,
    AgyAdapter,
    AnthropicMessagesProvider,
    ClaudeCodeAdapter,
    CodexAdapter,
    FreehandApiAdapter,
    FreehandCliAdapter,
    GeminiProvider,
    MeterSnapshot,
    OpenAIChatCompletionsProvider,
    OpenAIResponsesProvider,
    ToolCall,
    ToolDefinition,
    build_runtime_prompt,
    create_provider,
    discover_agents,
    format_meter_line,
    get_agent,
    list_agents,
)
from weave.agents.base import build_zone2_mounts
from weave.agents.cli_harnesses import (
    _build_agy_settings_json,
    _collect_readable_lab_dirs,
    _infer_zone1_lab_home,
)
from weave.agents.prompt import build_branch_prompt, build_coordinator_prompt
from weave.lab.db import LabDB
from weave.lab.egress import HostEgressProxy, HostLlmRelay
from weave.paths import PathContainmentError
from weave.sandbox import BwrapSandbox
from weave.types import (
    BranchRecord,
    BranchState,
    EgressProfile,
    IsolationTier,
    RoundAllocation,
    TurnEvent,
)

# Valid 1x1 transparent PNG bytes encoded as base64 for multimodal image block tests.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _start_mock_llm_server(
    responder: Any,
) -> tuple[ThreadingHTTPServer, list[dict[str, Any]], threading.Thread]:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            body_json = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            entry = {
                "method": "POST",
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body_json,
            }
            captured.append(entry)
            status_code, resp_payload = responder(entry, len(captured) - 1)
            encoded = json.dumps(resp_payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            self.wfile.flush()

        def log_message(self, _format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured, thread


def _make_lab_tree(root: Path) -> dict[str, Path]:
    worktree = root / "worktree"
    host_state = root / "host_state"
    train_data = root / "train_data"
    records = root / "records"
    task_dir = root / "task"
    compute_docs = root / "compute_docs"
    sealed = root / "sealed"

    for d in (worktree, host_state, train_data, records, task_dir, compute_docs, sealed):
        d.mkdir(parents=True, exist_ok=True)

    (train_data / "dataset_meta.json").write_text('{"target_columns":["y"]}\n', encoding="utf-8")
    (records / "results.tsv").write_text("eval_id\tscore\n", encoding="utf-8")
    brief = task_dir / "brief.md"
    brief.write_text("# Task Brief\nPredict y from sequence.\n", encoding="utf-8")
    (compute_docs / "README.md").write_text("# Compute Docs\nUse weave exec.\n", encoding="utf-8")
    (sealed / "val_labels.tsv").write_text("row_id\ty\nr1\t0.5\n", encoding="utf-8")

    return {
        "worktree": worktree,
        "host_state": host_state,
        "train_data": train_data,
        "records": records,
        "task_brief": brief,
        "compute_docs": compute_docs,
        "sealed": sealed,
    }


def test_runtime_prompt_stays_under_220_words_and_contains_no_system_reminders(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)

    continuous_ctx = AgentContext(
        lab_id="demo-lab",
        session_mode="continuous",
        phase="research",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        task_brief_path=tree["task_brief"],
        compute_docs_dir=tree["compute_docs"],
        editable_transcript=True,
    )
    continuous_prompt = build_runtime_prompt(continuous_ctx)
    assert len(continuous_prompt.split()) <= 220
    lowered_cont = continuous_prompt.lower()
    assert "<system-reminder>" not in lowered_cont
    assert "</system-reminder>" not in lowered_cont
    assert "system-reminder" not in lowered_cont
    assert "checklist" not in lowered_cont
    assert "step 1" not in lowered_cont
    for required in (
        "/lab/data/train",
        "/lab/records",
        "/lab/task/brief.md",
        "/lab/compute/README.md",
        "weave exec",
        "weave eval",
        "weave decide",
        "/workspace/.weave_agent/transcript.json",
    ):
        assert required in continuous_prompt
    assert continuous_prompt.rstrip().endswith(
        "Reply without calling a tool when done to end the campaign."
    )

    episodic_ctx = AgentContext(
        lab_id="demo-lab",
        session_mode="episodic",
        phase="baseline",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        task_brief_path=tree["task_brief"],
        compute_docs_dir=tree["compute_docs"],
        editable_transcript=False,
    )
    episodic_prompt = build_runtime_prompt(episodic_ctx)
    assert len(episodic_prompt.split()) <= 220
    assert "<system-reminder>" not in episodic_prompt.lower()
    assert "/workspace/.weave_agent/transcript.json" not in episodic_prompt
    assert "baseline" in episodic_prompt
    assert episodic_prompt.rstrip().endswith(
        "Reply without calling a tool when this cycle is done; "
        "run `weave decide stop` when the campaign is complete."
    )

    for mode in ("continuous", "episodic"):
        for phase in ("baseline", "research"):
            for editable in (False, True):
                for use_host in (False, True):
                    ctx_mode = AgentContext(
                        lab_id="demo-lab",
                        session_mode=mode,
                        phase=phase,
                        worktree_dir=tree["worktree"],
                        host_state_dir=tree["host_state"],
                        train_data_dir=tree["train_data"],
                        records_dir=tree["records"],
                        task_brief_path=tree["task_brief"],
                        compute_docs_dir=tree["compute_docs"],
                        editable_transcript=editable,
                        baseline_budget_min=30 if phase == "baseline" else None,
                        baseline_max_evals=3 if phase == "baseline" else None,
                    )
                    rendered = build_runtime_prompt(ctx_mode, use_host_paths=use_host)
                    assert len(rendered.split()) <= 220, (
                        f"Prompt exceeded 220 words for {mode}/{phase}/"
                        f"editable={editable}/host={use_host}"
                    )
                    lowered = rendered.lower()
                    assert "system-reminder" not in lowered
                    assert "checklist" not in lowered
                    assert "step 1" not in lowered
                    assert "--gpu A,B,C" in rendered
                    assert "--min-vram-gb" in rendered
                    assert "--acquire-timeout" in rendered
                    exec_line = next(
                        ln for ln in rendered.splitlines() if ln.startswith("- `weave exec ")
                    )
                    eval_line = next(
                        ln for ln in rendered.splitlines() if ln.startswith("- `weave eval ")
                    )
                    for line in (exec_line, eval_line):
                        assert "--gpu A,B,C" in line
                        assert "--min-vram-gb" in line
                        assert "--acquire-timeout" in line

    meter_text = format_meter_line(
        MeterSnapshot(
            turn=3,
            max_turns=50,
            context_tokens=12400,
            context_window_tokens=200000,
            tokens_in=45200,
            tokens_cached=30000,
            tokens_out=1800,
            api_cost_usd=0.0842,
            compute_used=1.25,
            compute_limit=20.0,
            budget_unit="ccu",
            val_evals_used=2,
            max_val_evals=50,
            elapsed_s=252.0,
            best_score=0.7123,
            primary_metric="fragment_all.pearson_r",
            backend="colab",
            gpu_shape="T4",
        )
    )
    meter_lines = meter_text.splitlines()
    assert len(meter_lines) == 2
    assert all(line.startswith("[weave] ") for line in meter_lines)
    for token in ("turn 3", "ctx 12400", "in 45200", "cached 30000", "out 1800", "api $0.0842"):
        assert token in meter_text
    for token in ("compute 1.25/20.00 ccu", "val_evals 2/50", "elapsed 4m12s"):
        assert token in meter_text


def test_freehand_api_adapter_runs_bash_in_sandbox_keeps_api_key_out_of_zone2_and_adopts_valid_transcript_edits(  # noqa: E501
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)
    secret_key = "sk-zone1-only-super-secret-9988"

    def responder(entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        assert entry["headers"].get("authorization") == f"Bearer {secret_key}"
        if call_idx == 0:
            # Inspect environment, read-only lab paths, and rewrite transcript.json with a summary
            # + valid base64 image block to verify adoption on Turn 1.
            bash_script = f"""python3 - <<'PY'
import json, os
from pathlib import Path

assert os.environ.get("WEAVE_BROKER_SOCK") == "/run/weave/broker.sock"
assert os.environ.get("WEAVE_BROKER_TOKEN") == "tok-zone2-broker"
assert not any(k.endswith("_API_KEY") for k in os.environ)
assert "sk-zone1-" not in repr(dict(os.environ))
print("ENV_KEYS:" + ",".join(sorted(os.environ)))
assert Path("/lab/data/train/dataset_meta.json").is_file()
assert Path("/lab/records/results.tsv").is_file()
assert Path("/lab/task/brief.md").is_file()
assert Path("/lab/compute/README.md").is_file()
assert not Path({str(tree['sealed'] / 'val_labels.tsv')!r}).exists()

# Verify /lab/records is read-only inside Zone 2.
try:
    Path("/lab/records/tamper.txt").write_text("bad", encoding="utf-8")
    raise AssertionError("expected EROFS on /lab/records")
except OSError:
    pass

tp = Path("/workspace/.weave_agent/transcript.json")
msgs = json.loads(tp.read_text(encoding="utf-8"))
msgs[0]["content"] = [
    {{"type": "text", "text": "COMPACTED_USER_SUMMARY"}},
    {{"type": "image", "media_type": "image/png", "data": {_TINY_PNG_B64!r}}},
]
tp.write_text(json.dumps(msgs), encoding="utf-8")
print("SANDBOX_CHECK_AND_EDIT_OK")
PY"""
            return 200, {
                "id": "resp_1",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_bash_1",
                        "name": "bash",
                        "arguments": json.dumps({"command": bash_script, "timeout_s": 30}),
                    }
                ],
                "usage": {
                    "input_tokens": 120,
                    "input_tokens_details": {"cached_tokens": 20},
                    "output_tokens": 35,
                },
            }

        # Second turn: verify adopted edit (summary + image) and tool output + meter arrived.
        return 200, {
            "id": "resp_2",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Campaign finished cleanly."}],
                }
            ],
            "usage": {
                "input_tokens": 210,
                "input_tokens_details": {"cached_tokens": 50},
                "output_tokens": 12,
            },
        }

    server, captured, thread = _start_mock_llm_server(responder)
    try:
        broker_sock = sandbox_tmp_dir / "broker.sock"
        broker_sock.write_bytes(b"")

        sandbox = BwrapSandbox(use_cgroups=False)
        assert sandbox.is_available()

        ctx = AgentContext(
            lab_id="lab-freehand-test",
            session_mode="continuous",
            phase="research",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            train_data_dir=tree["train_data"],
            records_dir=tree["records"],
            task_brief_path=tree["task_brief"],
            compute_docs_dir=tree["compute_docs"],
            broker_sock=broker_sock,
            broker_token="tok-zone2-broker",
            sandbox=sandbox,
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
            api_key=secret_key,
            user_prompt="Run environment checks and stop.",
        )

        events: list[TurnEvent] = []
        adapter = FreehandApiAdapter()
        assert isinstance(adapter, AgentAdapter)
        assert adapter.capabilities == AgentCapabilities(
            editable_transcript=True,
            default_session_mode="continuous",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

        result = adapter.run_session(ctx, on_event=events.append)
        assert result.status == "completed"
        assert result.returncode == 0
        assert result.turns == 2
        assert result.isolation_tier == IsolationTier.TIER_A_STRICT
        assert result.final_text == "Campaign finished cleanly."
        assert result.tokens_in == 330
        assert result.tokens_cached == 70
        assert result.tokens_out == 47

        # Verify Turn 2 HTTP payload adopted the compacted user summary + image block.
        assert len(captured) == 2
        turn2_input = captured[1]["body"]["input"]
        serialized_t2 = json.dumps(turn2_input)
        assert "COMPACTED_USER_SUMMARY" in serialized_t2
        assert _TINY_PNG_B64 in serialized_t2
        assert "SANDBOX_CHECK_AND_EDIT_OK" in serialized_t2
        assert "[weave] turn " in serialized_t2
        assert secret_key not in serialized_t2
        assert "OPENAI_API_KEY" not in serialized_t2

        # Verify Zone 1 calltrace.jsonl captured both unpruned turns without API key leakage.
        calltrace_path = tree["host_state"] / "calltrace.jsonl"
        assert calltrace_path.is_file()
        calltrace_lines = calltrace_path.read_text(encoding="utf-8").splitlines()
        assert len(calltrace_lines) == 2
        assert secret_key not in calltrace_path.read_text(encoding="utf-8")

        # Verify Zone 1 last_good snapshot and emitted events.
        last_good = tree["host_state"] / "transcript.last_good.json"
        assert last_good.is_file()
        assert any(ev.event_type == "transcript_adopted" for ev in events)
        assert any(ev.event_type == "session_completed" for ev in events)
        assert all(ev.isolation_tier == IsolationTier.TIER_A_STRICT for ev in events)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_freehand_api_adapter_rolls_back_malformed_transcript_edit_to_last_good(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)

    def responder(_entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            corrupt_cmd = (
                "python3 -c 'from pathlib import Path; "
                "Path(\"/workspace/.weave_agent/transcript.json\").write_text(\"{corrupt json\")'"
            )
            return 200, {
                "id": "r1",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "bash",
                        "arguments": json.dumps({"command": corrupt_cmd}),
                    }
                ],
                "usage": {"input_tokens": 50, "output_tokens": 10},
            }
        if call_idx == 1:
            # Also verify invalid base64 image block triggers rollback.
            bad_img_cmd = (
                "python3 - <<'PY'\n"
                "import json\n"
                "from pathlib import Path\n"
                "tp = Path('/workspace/.weave_agent/transcript.json')\n"
                "msgs = json.loads(tp.read_text())\n"
                "msgs[0]['content'] = [\n"
                "    {'type': 'image', 'media_type': 'image/png', 'data': '%%%bad%%%'}\n"
                "]\n"
                "tp.write_text(json.dumps(msgs))\n"
                "PY"
            )
            return 200, {
                "id": "r2",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "c2",
                        "name": "bash",
                        "arguments": json.dumps({"command": bad_img_cmd}),
                    }
                ],
                "usage": {"input_tokens": 60, "output_tokens": 10},
            }
        return 200, {
            "id": "r3",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Recovered after rollback."}],
                }
            ],
            "usage": {"input_tokens": 70, "output_tokens": 8},
        }

    server, captured, thread = _start_mock_llm_server(responder)
    try:
        ctx = AgentContext(
            lab_id="lab-rollback-test",
            session_mode="continuous",
            phase="research",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
            api_key="sk-rollback-test",
            user_prompt="Initial prompt.",
        )
        events: list[TurnEvent] = []
        result = FreehandApiAdapter().run_session(ctx, on_event=events.append)
        assert result.status == "completed"
        assert result.turns == 3

        rollback_events = [ev for ev in events if ev.event_type == "transcript_rollback"]
        assert len(rollback_events) == 2

        # Turn 2 and Turn 3 user/tool inputs must preserve valid history + rollback note.
        t2_input = captured[1]["body"]["input"]
        assert t2_input[0]["role"] == "user"
        assert "Initial prompt." in json.dumps(t2_input[0])
        t2_tool_outputs = [
            item["output"] for item in t2_input if item.get("type") == "function_call_output"
        ]
        assert len(t2_tool_outputs) == 1
        assert "restored from last valid snapshot" in t2_tool_outputs[0]

        t3_input = captured[2]["body"]["input"]
        t3_tool_outputs = [
            item["output"] for item in t3_input if item.get("type") == "function_call_output"
        ]
        assert len(t3_tool_outputs) == 2
        assert "restored from last valid snapshot" in t3_tool_outputs[1]

        # Transcript on disk must be valid JSON matching Zone 1 last_good.json.
        disk_transcript = json.loads(
            (tree["worktree"] / ".weave_agent" / "transcript.json").read_text(encoding="utf-8")
        )
        last_good = json.loads(
            (tree["host_state"] / "transcript.last_good.json").read_text(encoding="utf-8")
        )
        assert disk_transcript == last_good
        assert disk_transcript[0]["content"].startswith("Initial prompt.")
        assert len(disk_transcript) == 6  # user, asst1, tool1, asst2, tool2, asst3

        # Also test between-turn external corruption rollback before an API call.
        tree2 = _make_lab_tree(sandbox_tmp_dir / "between")
        between_events: list[TurnEvent] = []
        corrupted_between = False

        def on_ev_corrupt(ev: TurnEvent) -> None:
            nonlocal corrupted_between
            between_events.append(ev)
            if ev.event_type == "tool_result" and not corrupted_between:
                corrupted_between = True
                (tree2["worktree"] / ".weave_agent" / "transcript.json").write_text(
                    '[{"role": "bogus_role", "content": "bad"}]',
                    encoding="utf-8",
                )

        def between_responder(_entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
            if call_idx == 0:
                return 200, {
                    "id": "b1",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "cb1",
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo BETWEEN_OK"}),
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }
            return 200, {
                "id": "b2",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Between-turn rollback ok."}],
                    }
                ],
                "usage": {"input_tokens": 15, "output_tokens": 5},
            }

        b_server, b_captured, b_thread = _start_mock_llm_server(between_responder)
        try:
            b_ctx = AgentContext(
                lab_id="lab-between-rollback",
                session_mode="continuous",
                worktree_dir=tree2["worktree"],
                host_state_dir=tree2["host_state"],
                sandbox=BwrapSandbox(use_cgroups=False),
                provider="openai",
                model="gpt-5-mini",
                api_base=f"http://127.0.0.1:{b_server.server_address[1]}/v1",
                api_key="sk-between",
                user_prompt="Between test.",
            )
            b_res = FreehandApiAdapter().run_session(b_ctx, on_event=on_ev_corrupt)
            assert b_res.status == "completed"
            assert any(ev.event_type == "transcript_rollback" for ev in between_events)
            b_t2_items = b_captured[1]["body"]["input"]
            assert not any(item.get("role") == "bogus_role" for item in b_t2_items)
            assert '"bad"' not in json.dumps(b_t2_items)
            assert "restored from last valid snapshot" in json.dumps(b_t2_items)
        finally:
            b_server.shutdown()
            b_server.server_close()
            b_thread.join(timeout=2.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_cli_adapters_build_expected_non_timeout_args_and_stamp_honest_isolation_tiers(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)
    stub_dir = sandbox_tmp_dir / "bin"
    stub_dir.mkdir()

    # Create a tiny executable stub for `agy` emitting stream-json NDJSON.
    agy_stub = stub_dir / "agy"
    agy_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps({'type':'assistant','message':'working'}), flush=True)\n"
        "print(json.dumps({'type':'result','result':'agy done',"
        "'usage':{'input_tokens':15,'output_tokens':5}}), flush=True)\n",
        encoding="utf-8",
    )
    agy_stub.chmod(0o755)

    agy_ctx = AgentContext(
        lab_id="lab-cli",
        session_mode="episodic",
        phase="research",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        task_brief_path=tree["task_brief"],
        compute_docs_dir=tree["compute_docs"],
        cli_binary=str(agy_stub),
    )

    agy = AgyAdapter()
    assert agy.capabilities.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH
    assert agy.capabilities.default_session_mode == "episodic"
    assert agy.capabilities.editable_transcript is False
    agy_cmd = agy.build_command(agy_ctx)
    assert agy_cmd[0] == str(agy_stub)
    assert "--print-timeout" in agy_cmd
    assert agy_cmd[agy_cmd.index("--print-timeout") + 1] == "0"
    assert "--output-format" in agy_cmd
    assert agy_cmd[agy_cmd.index("--output-format") + 1] == "stream-json"
    assert "--sandbox" in agy_cmd
    add_dirs = [agy_cmd[i + 1] for i, tok in enumerate(agy_cmd) if tok == "--add-dir"]
    assert str(tree["worktree"]) in add_dirs
    assert str(tree["train_data"]) in add_dirs
    assert str(tree["records"]) in add_dirs
    assert str(tree["sealed"]) not in add_dirs
    assert str(tree["host_state"]) not in add_dirs
    agy_prompt = agy_cmd[agy_cmd.index("-p") + 1]
    assert "/workspace/.weave_agent/transcript.json" not in agy_prompt
    assert "/lab/data/train" not in agy_prompt
    assert "/lab/records" not in agy_prompt
    assert "/workspace" not in agy_prompt
    assert str(tree["worktree"].resolve()) in agy_prompt
    assert str(tree["train_data"].resolve()) in agy_prompt
    assert str(tree["records"].resolve()) in agy_prompt
    assert str(tree["task_brief"].resolve()) in agy_prompt
    assert str((tree["compute_docs"] / "README.md").resolve()) in agy_prompt
    assert len(build_runtime_prompt(agy_ctx, use_host_paths=True).split()) <= 220

    # A brief.md file placed directly in a parent dir containing host_state/sealed must NOT expose
    # that parent dir via --add-dir, and explicit dir mounts enclosing sealed/ must fail closed.
    unsafe_brief = sandbox_tmp_dir / "brief.md"
    unsafe_brief.write_text("# Root Brief\n", encoding="utf-8")
    safe_parent_ctx = AgentContext(
        lab_id="lab-parent-guard",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        task_brief_path=unsafe_brief,
        cli_binary=str(agy_stub),
    )
    safe_parent_cmd = agy.build_command(safe_parent_ctx)
    safe_add_dirs = [
        safe_parent_cmd[i + 1] for i, tok in enumerate(safe_parent_cmd) if tok == "--add-dir"
    ]
    assert str(sandbox_tmp_dir.resolve()) not in safe_add_dirs

    bad_mount_ctx = AgentContext(
        lab_id="lab-bad-mount",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=sandbox_tmp_dir,
        cli_binary=str(agy_stub),
    )
    with pytest.raises(PathContainmentError):
        agy.build_command(bad_mount_ctx)

    agy_events: list[TurnEvent] = []
    agy_res = agy.run_session(agy_ctx, on_event=agy_events.append)
    assert agy_res.status == "completed"
    assert agy_res.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH
    assert agy_res.final_text == "agy done"
    assert agy_res.tokens_in == 15
    assert agy_res.tokens_out == 5
    assert any(ev.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH for ev in agy_events)

    # Check ClaudeCodeAdapter and CodexAdapter arg shapes & Tier B default / Tier A with relay.
    claude = ClaudeCodeAdapter()
    assert claude.capabilities.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH
    claude_cmd = claude.build_command(agy_ctx)
    assert "-p" in claude_cmd
    assert "--output-format" in claude_cmd
    assert claude_cmd[claude_cmd.index("--output-format") + 1] == "stream-json"

    codex = CodexAdapter()
    assert codex.capabilities.isolation_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH
    codex_cmd = codex.build_command(agy_ctx)
    assert codex_cmd[1] == "exec"
    assert "--json" in codex_cmd

    # FreehandCliAdapter: TIER_A_STRICT, continuous, editable_transcript=True, fails closed without
    # sandbox/llm_relay_sock, and executes in Zone 2 paired with HostLlmRelay without host key.
    freehand_cli = FreehandCliAdapter()
    assert freehand_cli.capabilities == AgentCapabilities(
        editable_transcript=True,
        default_session_mode="continuous",
        isolation_tier=IsolationTier.TIER_A_STRICT,
    )
    freehand_cmd = freehand_cli.build_command(agy_ctx)
    assert "-p" in freehand_cmd
    assert "/workspace/.weave_agent/transcript.json" in freehand_cmd[freehand_cmd.index("-p") + 1]

    with pytest.raises(ValueError, match=r"sandbox|llm_relay"):
        freehand_cli.run_session(agy_ctx)

    # Live HostLlmRelay + Zone 2 BwrapSandbox verification for FreehandCliAdapter.
    def upstream_responder(entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        assert entry["headers"].get("authorization") == "Bearer real-host-key-123"
        return 200, {"ok": True, "echo": entry["body"].get("ping")}

    upstream_server, upstream_captured, upstream_thread = _start_mock_llm_server(
        upstream_responder
    )
    db = LabDB(tree["host_state"] / "lab.db")
    llm_relay_sock = tree["host_state"] / "llm_relay.sock"
    freehand_stub = tree["worktree"] / "freehand_stub.py"
    freehand_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, urllib.request\n"
        "assert 'real-host-key-123' not in repr(dict(os.environ))\n"
        "assert 'sk-leaked-cli-env' not in repr(dict(os.environ))\n"
        "assert os.environ.get('WEAVE_CUSTOM_FLAG') == 'zone2-cli-ok'\n"
        "base_url = os.environ['OPENAI_BASE_URL'].rstrip('/')\n"
        "req = urllib.request.Request(\n"
        "    f'{base_url}/chat/completions',\n"
        "    data=json.dumps({'ping': 'zone2-hello'}).encode('utf-8'),\n"
        "    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer dummy'},\n"
        "    method='POST',\n"
        ")\n"
        "with urllib.request.urlopen(req, timeout=5) as resp:\n"
        "    payload = json.loads(resp.read().decode('utf-8'))\n"
        "print(json.dumps({'type': 'result', 'result': payload['echo']}), flush=True)\n",
        encoding="utf-8",
    )
    freehand_stub.chmod(0o755)

    relay = HostLlmRelay(
        llm_relay_sock,
        f"http://127.0.0.1:{upstream_server.server_address[1]}",
        api_key="real-host-key-123",
        allowed_paths=["/v1/chat/completions"],
        db=db,
    )
    try:
        with relay.in_thread():
            fh_ctx = AgentContext(
                lab_id="lab-freehand-cli",
                session_mode="continuous",
                phase="baseline",
                worktree_dir=tree["worktree"],
                host_state_dir=tree["host_state"],
                train_data_dir=tree["train_data"],
                records_dir=tree["records"],
                task_brief_path=tree["task_brief"],
                compute_docs_dir=tree["compute_docs"],
                sandbox=BwrapSandbox(use_cgroups=False),
                llm_relay_sock=llm_relay_sock,
                api_key="real-host-key-123",
                cli_binary="/workspace/freehand_stub.py",
                cli_env={
                    "WEAVE_CUSTOM_FLAG": "zone2-cli-ok",
                    "OPENAI_API_KEY": "sk-leaked-cli-env",
                },
            )
            fh_events: list[TurnEvent] = []
            fh_res = freehand_cli.run_session(fh_ctx, on_event=fh_events.append)
            assert fh_res.status == "completed"
            assert fh_res.isolation_tier == IsolationTier.TIER_A_STRICT
            assert fh_res.final_text == "zone2-hello"
            assert len(upstream_captured) == 1
            assert all(ev.isolation_tier == IsolationTier.TIER_A_STRICT for ev in fh_events)
    finally:
        db.close()
        upstream_server.shutdown()
        upstream_server.server_close()
        upstream_thread.join(timeout=2.0)


def test_agent_registry_discovers_all_five_adapters() -> None:
    assert AGENT_ENTRY_POINT_GROUP == "weave.agents"
    names = list_agents()
    assert names == ["agy", "claude", "codex", "freehand", "freehand_api"]

    discovered = discover_agents()
    assert set(discovered) == {"agy", "claude", "codex", "freehand", "freehand_api"}

    for name in names:
        adapter = get_agent(name)
        assert isinstance(adapter, AgentAdapter)
        assert adapter.name == name

    with pytest.raises(KeyError, match="Unknown agent"):
        get_agent("nonexistent-agent")


def test_providers_translate_and_parse_openai_anthropic_and_gemini_http_responses() -> None:
    def responder(entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        path = entry["path"]
        headers = entry["headers"]
        if path == "/v1/responses":
            assert headers.get("authorization") == "Bearer key-openai"
            return 200, {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "thinking"}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_resp_1",
                        "name": "bash",
                        "arguments": '{"command":"ls","timeout_s":10}',
                    },
                ],
                "usage": {
                    "input_tokens": 100,
                    "input_tokens_details": {"cached_tokens": 25},
                    "output_tokens": 15,
                },
            }
        if path == "/v1/chat/completions":
            assert headers.get("authorization") == "Bearer key-chat"
            return 200, {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "chat reply",
                            "tool_calls": [
                                {
                                    "id": "call_chat_1",
                                    "type": "function",
                                    "function": {
                                        "name": "bash",
                                        "arguments": '{"command":"pwd"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": 10},
                    "completion_tokens": 20,
                },
            }
        if path == "/v1/messages":
            assert headers.get("x-api-key") == "key-anthropic"
            assert headers.get("anthropic-version") == "2023-06-01"
            return 200, {
                "content": [
                    {"type": "text", "text": "claude note"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "bash",
                        "input": {"command": "echo hi"},
                    },
                ],
                "usage": {
                    "input_tokens": 50,
                    "cache_read_input_tokens": 30,
                    "cache_creation_input_tokens": 10,
                    "output_tokens": 18,
                },
            }
        if path == "/v1beta/models/gemini-2.5-pro:generateContent":
            assert headers.get("x-goog-api-key") == "key-gemini"
            return 200, {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "gem note"},
                                {
                                    "functionCall": {
                                        "name": "bash",
                                        "args": {"command": "date"},
                                    }
                                },
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 70,
                    "cachedContentTokenCount": 14,
                    "candidatesTokenCount": 11,
                },
            }
        return 404, {"error": f"unexpected path {path}"}

    server, captured, thread = _start_mock_llm_server(responder)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    bash_tool = ToolDefinition(
        name="bash",
        description="Run shell command",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}},
            "required": ["command"],
        },
    )
    sample_messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect plot"},
                {"type": "image", "media_type": "image/png", "data": _TINY_PNG_B64},
            ],
        },
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{"id": "prev_1", "name": "bash", "arguments": {"command": "true"}}],
        },
        {"role": "tool", "tool_call_id": "prev_1", "name": "bash", "content": "exit_code: 0"},
    ]

    try:
        p_resp = create_provider(
            "openai",
            model="gpt-5",
            api_base=f"{base_url}/v1",
            api_key="key-openai",
        )
        assert isinstance(p_resp, OpenAIResponsesProvider)
        blocks, calls, usage, cost = p_resp.complete(
            messages=sample_messages,
            system_prompt="System facts.",
            tools=[bash_tool],
        )
        assert blocks == [{"type": "text", "text": "thinking"}]
        assert calls == [
            ToolCall(
                id="call_resp_1",
                name="bash",
                arguments={"command": "ls", "timeout_s": 10},
            )
        ]
        assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (100, 25, 15)
        assert cost >= 0.0

        p_chat = create_provider(
            "openai_completions",
            model="gpt-4o",
            api_base=f"{base_url}/v1",
            api_key="key-chat",
        )
        assert isinstance(p_chat, OpenAIChatCompletionsProvider)
        blocks, calls, usage, _ = p_chat.complete(
            messages=sample_messages,
            system_prompt="System facts.",
            tools=[bash_tool],
        )
        assert blocks == [{"type": "text", "text": "chat reply"}]
        assert calls == [ToolCall(id="call_chat_1", name="bash", arguments={"command": "pwd"})]
        assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (80, 10, 20)

        p_anth = create_provider(
            "anthropic",
            model="claude-sonnet-4",
            api_base=base_url,
            api_key="key-anthropic",
        )
        assert isinstance(p_anth, AnthropicMessagesProvider)
        blocks, calls, usage, _ = p_anth.complete(
            messages=sample_messages,
            system_prompt="System facts.",
            tools=[bash_tool],
        )
        assert blocks == [{"type": "text", "text": "claude note"}]
        assert calls == [ToolCall(id="toolu_1", name="bash", arguments={"command": "echo hi"})]
        assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (90, 30, 18)

        p_gem = create_provider(
            "gemini",
            model="gemini-2.5-pro",
            api_base=f"{base_url}/v1beta",
            api_key="key-gemini",
        )
        assert isinstance(p_gem, GeminiProvider)
        blocks, calls, usage, _ = p_gem.complete(
            messages=sample_messages,
            system_prompt="System facts.",
            tools=[bash_tool],
        )
        assert blocks == [{"type": "text", "text": "gem note"}]
        assert len(calls) == 1
        assert calls[0].name == "bash"
        assert calls[0].arguments == {"command": "date"}
        assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (70, 14, 11)
        assert len(captured) == 4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_freehand_api_truncates_large_output_saves_log_and_supports_interrupt_and_containment(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)

    # host_state_dir inside worktree_dir must fail closed.
    with pytest.raises(PathContainmentError):
        AgentContext(
            lab_id="bad-containment",
            session_mode="continuous",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["worktree"] / "leaky_state",
        )

    # Large tool output truncation + full turn_0000.log preservation.
    def big_responder(_entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            return 200, {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "big_1",
                        "name": "bash",
                        "arguments": json.dumps(
                            {
                                "command": "python3 -c \"print('X' * 5000)\"",
                                "timeout_s": 999999,
                            }
                        ),
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        return 200, {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    server, captured, thread = _start_mock_llm_server(big_responder)
    try:
        ctx = AgentContext(
            lab_id="lab-truncate",
            session_mode="continuous",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
            api_key="sk-trunc",
            tool_output_max_chars=500,
        )
        res = FreehandApiAdapter().run_session(ctx)
        assert res.status == "completed"
        full_log = tree["worktree"] / ".weave_agent" / "outputs" / "turn_0000.log"
        assert full_log.is_file()
        assert "X" * 5000 in full_log.read_text(encoding="utf-8")
        turn1_tool_output = json.dumps(captured[1]["body"]["input"])
        assert "/workspace/.weave_agent/outputs/turn_0000.log" in turn1_tool_output
        assert "X" * 5000 not in turn1_tool_output
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Interrupt mid-bash terminates Zone 2 process group promptly.
    adapter = FreehandApiAdapter()

    def slow_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        threading.Timer(0.3, adapter.interrupt).start()
        return 200, {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "slow_1",
                    "name": "bash",
                    "arguments": json.dumps({"command": "sleep 30", "timeout_s": 60}),
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    slow_server, _, slow_thread = _start_mock_llm_server(slow_responder)
    try:
        ctx_slow = AgentContext(
            lab_id="lab-interrupt",
            session_mode="continuous",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{slow_server.server_address[1]}/v1",
            api_key="sk-int",
        )
        t0 = time.monotonic()
        res_int = adapter.run_session(ctx_slow)
        elapsed = time.monotonic() - t0
        assert res_int.status == "interrupted"
        assert elapsed < 5.0
    finally:
        slow_server.shutdown()
        slow_server.server_close()
        slow_thread.join(timeout=2.0)


def test_freehand_api_wires_egress_net_relay_and_cli_adapters_support_interrupt_and_tier_a(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)
    db = LabDB(tree["host_state"] / "lab.db")
    egress_sock = tree["host_state"] / "egress.sock"
    proxy = HostEgressProxy(egress_sock, EgressProfile.PACKAGES_ONLY, db)

    def responder(_entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            check_proxy_cmd = (
                "python3 - <<'PY'\n"
                "import os, urllib.error, urllib.request\n"
                "proxy = os.environ.get('HTTP_PROXY', '')\n"
                "assert proxy.startswith('http://127.0.0.1:')\n"
                "opener = urllib.request.build_opener(\n"
                "    urllib.request.ProxyHandler({'http': proxy})\n"
                ")\n"
                "try:\n"
                "    opener.open('http://kaggle.com/blocked', timeout=3)\n"
                "    raise AssertionError('expected 403 from HostEgressProxy')\n"
                "except urllib.error.HTTPError as exc:\n"
                "    assert exc.code == 403, exc.code\n"
                "    print('EGRESS_PROXY_BLOCKED_403_OK')\n"
                "PY"
            )
            return 200, {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "egress_1",
                        "name": "bash",
                        "arguments": json.dumps({"command": check_proxy_cmd}),
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 10},
            }
        return 200, {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "egress ok"}],
                }
            ],
            "usage": {"input_tokens": 40, "output_tokens": 5},
        }

    server, captured, thread = _start_mock_llm_server(responder)
    try:
        with proxy.in_thread():
            ctx = AgentContext(
                lab_id="lab-egress-relay",
                session_mode="continuous",
                worktree_dir=tree["worktree"],
                host_state_dir=tree["host_state"],
                sandbox=BwrapSandbox(use_cgroups=False),
                egress_sock=egress_sock,
                provider="openai",
                model="gpt-5-mini",
                api_base=f"http://127.0.0.1:{server.server_address[1]}/v1",
                api_key="sk-egress",
            )
            res = FreehandApiAdapter().run_session(ctx)
            assert res.status == "completed"
            assert "EGRESS_PROXY_BLOCKED_403_OK" in json.dumps(captured[1]["body"]["input"])
            audits = db.list_egress_audit()
            assert any(row.domain == "kaggle.com" and not row.allowed for row in audits)
    finally:
        db.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Verify AgyAdapter.interrupt() terminates subprocess group promptly and Claude/Codex Tier A.
    sleep_stub = tree["worktree"] / "sleep_agy.py"
    sleep_stub.write_text(
        f"#!{sys.executable}\nimport time\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    sleep_stub.chmod(0o755)
    agy = AgyAdapter()
    sleep_ctx = AgentContext(
        lab_id="lab-agy-int",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        cli_binary=str(sleep_stub),
    )
    threading.Timer(0.25, agy.interrupt).start()
    t0 = time.monotonic()
    int_res = agy.run_session(sleep_ctx)
    assert int_res.status == "interrupted"
    assert (time.monotonic() - t0) < 5.0

    relay_sock = tree["host_state"] / "dummy_relay.sock"
    relay_sock.write_bytes(b"")
    claude_tier_a = ClaudeCodeAdapter(use_llm_relay=True)
    codex_tier_a = CodexAdapter(use_llm_relay=True)
    assert claude_tier_a.capabilities.isolation_tier == IsolationTier.TIER_A_STRICT
    assert codex_tier_a.capabilities.isolation_tier == IsolationTier.TIER_A_STRICT
    tier_a_ctx = AgentContext(
        lab_id="lab-tier-a-cli",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        sandbox=BwrapSandbox(use_cgroups=False),
        llm_relay_sock=relay_sock,
    )
    assert "--cd" in codex_tier_a.build_command(tier_a_ctx)
    assert "/workspace" in codex_tier_a.build_command(tier_a_ctx)
    assert "--add-dir" not in claude_tier_a.build_command(tier_a_ctx)


def test_freehand_api_resumes_missing_symlink_transcript_episodic_prompt_and_interrupt_tool_closure(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir)
    agent_dir = tree["worktree"] / ".weave_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    last_good = tree["host_state"] / "transcript.last_good.json"
    prior_history = [
        {"role": "user", "content": "Episode 1 prompt"},
        {"role": "assistant", "content": "Episode 1 summary."},
    ]
    last_good.write_text(json.dumps(prior_history), encoding="utf-8")

    # 1. Missing transcript.json on resume must restore from last_good without wiping history.
    def resume_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        return 200, {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Resumed"}],
                }
            ],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    srv1, cap1, th1 = _start_mock_llm_server(resume_responder)
    try:
        ctx_missing = AgentContext(
            lab_id="lab-resume-missing",
            session_mode="continuous",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv1.server_address[1]}/v1",
            api_key="sk-resume",
            user_prompt="Should not wipe prior history",
        )
        events1: list[TurnEvent] = []
        res1 = FreehandApiAdapter().run_session(ctx_missing, on_event=events1.append)
        assert res1.status == "completed"
        assert any(ev.event_type == "transcript_restored" for ev in events1)
        sent_input = cap1[0]["body"]["input"]
        assert "Episode 1 prompt" in json.dumps(sent_input)
        assert "Episode 1 summary." in json.dumps(sent_input)
        assert sent_input[-1]["role"] == "user"
        assert "Should not wipe prior history" in json.dumps(sent_input[-1])
        assert (agent_dir / "transcript.json").is_file()
    finally:
        srv1.shutdown()
        srv1.server_close()
        th1.join(timeout=2.0)

    # 2. Symlinked transcript.json on resume + episodic mode honors fresh user_prompt.
    transcript_path = agent_dir / "transcript.json"
    transcript_path.unlink()
    transcript_path.symlink_to("/etc/hostname")

    srv2, cap2, th2 = _start_mock_llm_server(resume_responder)
    try:
        ctx_episodic = AgentContext(
            lab_id="lab-resume-episodic",
            session_mode="episodic",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv2.server_address[1]}/v1",
            api_key="sk-resume",
            user_prompt="Episode 2 task instruction.",
        )
        events2: list[TurnEvent] = []
        res2 = FreehandApiAdapter().run_session(ctx_episodic, on_event=events2.append)
        assert res2.status == "completed"
        assert not transcript_path.is_symlink()
        assert any(ev.event_type == "transcript_rollback" for ev in events2)
        sent_ep2 = json.dumps(cap2[0]["body"]["input"])
        assert "Episode 1 summary." in sent_ep2
        assert "Episode 2 task instruction." in sent_ep2
    finally:
        srv2.shutdown()
        srv2.server_close()
        th2.join(timeout=2.0)

    # 3. Interrupt mid-bash closes pending tool_calls cleanly so resume never sees dangling calls.
    tree_int = _make_lab_tree(sandbox_tmp_dir / "int_close")
    int_adapter = FreehandApiAdapter()

    def int_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        threading.Timer(0.25, int_adapter.interrupt).start()
        return 200, {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_pending_1",
                    "name": "bash",
                    "arguments": json.dumps({"command": "sleep 30", "timeout_s": 60}),
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    srv3, _, th3 = _start_mock_llm_server(int_responder)
    try:
        ctx_int = AgentContext(
            lab_id="lab-int-close",
            session_mode="continuous",
            worktree_dir=tree_int["worktree"],
            host_state_dir=tree_int["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv3.server_address[1]}/v1",
            api_key="sk-int",
        )
        res_int = int_adapter.run_session(ctx_int)
        assert res_int.status == "interrupted"
        saved_lg = json.loads(
            (tree_int["host_state"] / "transcript.last_good.json").read_text(encoding="utf-8")
        )
        assert saved_lg[-1]["role"] == "tool"
        assert saved_lg[-1]["tool_call_id"] == "call_pending_1"
        assert "[interrupted]" in saved_lg[-1]["content"]
    finally:
        srv3.shutdown()
        srv3.server_close()
        th3.join(timeout=2.0)


def test_freehand_api_handles_provider_error_node_tampering_and_spawn_interrupt_race(
    sandbox_tmp_dir: Path,
) -> None:
    # 1. ProviderError returns SessionResult(status="error") and emits session_error.
    tree_err = _make_lab_tree(sandbox_tmp_dir / "err")

    def fail_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        return 500, {"error": "upstream boom"}

    srv_err, _, th_err = _start_mock_llm_server(fail_responder)
    try:
        ctx_err = AgentContext(
            lab_id="lab-provider-err",
            session_mode="continuous",
            worktree_dir=tree_err["worktree"],
            host_state_dir=tree_err["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv_err.server_address[1]}/v1",
            api_key="sk-err",
        )
        err_events: list[TurnEvent] = []
        res_err = FreehandApiAdapter().run_session(ctx_err, on_event=err_events.append)
        assert res_err.status == "error"
        assert res_err.returncode == 1
        assert res_err.error and "500" in res_err.error
        assert any(ev.event_type == "session_error" for ev in err_events)
    finally:
        srv_err.shutdown()
        srv_err.server_close()
        th_err.join(timeout=2.0)

    # 2. Replacing transcript.json with a non-empty directory and outputs with a regular file
    # inside bash heals cleanly and rolls back without crashing Zone 1.
    tree_dir = _make_lab_tree(sandbox_tmp_dir / "dir_tamper")

    def dir_tamper_responder(_entry: dict[str, Any], call_idx: int) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            tamper_cmd = (
                "python3 - <<'PY'\n"
                "import shutil\n"
                "from pathlib import Path\n"
                "tp = Path('/workspace/.weave_agent/transcript.json')\n"
                "tp.unlink()\n"
                "tp.mkdir()\n"
                "(tp / 'nested.txt').write_text('x', encoding='utf-8')\n"
                "out = Path('/workspace/.weave_agent/outputs')\n"
                "shutil.rmtree(out)\n"
                "out.write_text('file_instead_of_dir', encoding='utf-8')\n"
                "print('TAMPERED_NODES')\n"
                "PY"
            )
            return 200, {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "tamper_1",
                        "name": "bash",
                        "arguments": json.dumps({"command": tamper_cmd}),
                    }
                ],
                "usage": {"input_tokens": 15, "output_tokens": 10},
            }
        return 200, {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "healed"}]}],
            "usage": {"input_tokens": 25, "output_tokens": 5},
        }

    srv_dir, cap_dir, th_dir = _start_mock_llm_server(dir_tamper_responder)
    try:
        ctx_dir = AgentContext(
            lab_id="lab-dir-tamper",
            session_mode="continuous",
            worktree_dir=tree_dir["worktree"],
            host_state_dir=tree_dir["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv_dir.server_address[1]}/v1",
            api_key="sk-tamper",
            user_prompt="Tamper test.",
        )
        tamper_events: list[TurnEvent] = []
        res_dir = FreehandApiAdapter().run_session(ctx_dir, on_event=tamper_events.append)
        assert res_dir.status == "completed"
        assert res_dir.final_text == "healed"
        assert any(ev.event_type == "transcript_rollback" for ev in tamper_events)
        assert (tree_dir["worktree"] / ".weave_agent" / "transcript.json").is_file()
        assert (tree_dir["worktree"] / ".weave_agent" / "outputs").is_dir()
        assert "directory disallowed at transcript.json" in json.dumps(cap_dir[1]["body"]["input"])
    finally:
        srv_dir.shutdown()
        srv_dir.server_close()
        th_dir.join(timeout=2.0)

    # 3. Spawn/interrupt race: interrupt() called during popen() before _active_proc assignment
    # must still terminate the spawned process group immediately in both FreehandApi and CLI.
    tree_race = _make_lab_tree(sandbox_tmp_dir / "race")
    race_adapter = FreehandApiAdapter()

    class RacingSandbox(BwrapSandbox):
        def popen(self, spec: Any, **kwargs: Any) -> Any:
            proc = super().popen(spec, **kwargs)
            race_adapter.interrupt()
            return proc

    def race_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        return 200, {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "race_1",
                    "name": "bash",
                    "arguments": json.dumps({"command": "sleep 30", "timeout_s": 60}),
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    srv_race, _, th_race = _start_mock_llm_server(race_responder)
    try:
        ctx_race = AgentContext(
            lab_id="lab-spawn-race",
            session_mode="continuous",
            worktree_dir=tree_race["worktree"],
            host_state_dir=tree_race["host_state"],
            sandbox=RacingSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv_race.server_address[1]}/v1",
            api_key="sk-race",
        )
        t0 = time.monotonic()
        res_race = race_adapter.run_session(ctx_race)
        assert res_race.status == "interrupted"
        assert (time.monotonic() - t0) < 5.0
    finally:
        srv_race.shutdown()
        srv_race.server_close()
        th_race.join(timeout=2.0)

    # CLI adapter spawn/interrupt race.
    sleep_stub = tree_race["worktree"] / "sleep_race.py"
    sleep_stub.write_text(
        f"#!{sys.executable}\nimport time\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    sleep_stub.chmod(0o755)

    class RacingAgyAdapter(AgyAdapter):
        def _spawn_process(self, ctx: AgentContext, cmd: list[str], tier: IsolationTier) -> Any:
            proc = super()._spawn_process(ctx, cmd, tier)
            self.interrupt()
            return proc

    cli_race = RacingAgyAdapter()
    t1 = time.monotonic()
    cli_race_res = cli_race.run_session(
        AgentContext(
            lab_id="lab-cli-race",
            session_mode="episodic",
            worktree_dir=tree_race["worktree"],
            host_state_dir=tree_race["host_state"],
            cli_binary=str(sleep_stub),
        )
    )
    assert cli_race_res.status == "interrupted"
    assert (time.monotonic() - t1) < 5.0


def test_freehand_api_replaces_agent_dir_symlink_before_writing_large_output_log(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir / "agent_dir_symlink")
    outside_dir = sandbox_tmp_dir / "outside_host_target"
    outside_outputs = outside_dir / "outputs"
    outside_outputs.mkdir(parents=True, exist_ok=True)
    sentinel_file = outside_outputs / "turn_0000.log"

    def symlink_attack_responder(
        _entry: dict[str, Any], call_idx: int
    ) -> tuple[int, dict[str, Any]]:
        if call_idx == 0:
            # Replace /workspace/.weave_agent with a symlink to outside_dir AND emit > max_chars
            # output so Zone 1 writes turn_0000.log immediately after bash finishes.
            cmd = (
                "python3 - <<'PY'\n"
                "import os, shutil\n"
                "from pathlib import Path\n"
                "agent = Path('/workspace/.weave_agent')\n"
                "shutil.rmtree(agent)\n"
                f"os.symlink({str(outside_dir)!r}, agent)\n"
                "print('Z' * 1200)\n"
                "PY"
            )
            return 200, {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "sym_1",
                        "name": "bash",
                        "arguments": json.dumps({"command": cmd}),
                    }
                ],
                "usage": {"input_tokens": 15, "output_tokens": 10},
            }
        return 200, {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "safe"}]}],
            "usage": {"input_tokens": 25, "output_tokens": 5},
        }

    srv, _, th = _start_mock_llm_server(symlink_attack_responder)
    try:
        ctx = AgentContext(
            lab_id="lab-agent-dir-symlink",
            session_mode="continuous",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            api_key="sk-sym",
            tool_output_max_chars=300,
        )
        events: list[TurnEvent] = []
        res = FreehandApiAdapter().run_session(ctx, on_event=events.append)
        assert res.status == "completed"
        assert res.final_text == "safe"
        # Outside host target must NEVER receive turn_0000.log.
        assert not sentinel_file.exists()
        # .weave_agent and outputs must be real directories inside worktree with turn_0000.log.
        agent_dir = tree["worktree"] / ".weave_agent"
        outputs_dir = agent_dir / "outputs"
        assert agent_dir.is_dir() and not agent_dir.is_symlink()
        assert outputs_dir.is_dir() and not outputs_dir.is_symlink()
        real_log = outputs_dir / "turn_0000.log"
        assert real_log.is_file()
        assert "Z" * 1200 in real_log.read_text(encoding="utf-8")
        assert any(ev.event_type == "transcript_rollback" for ev in events)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_final_review_provider_tool_protocols_and_claude_stream_json(
    sandbox_tmp_dir: Path,
) -> None:
    # 1. I14: OpenAIChatCompletionsProvider queues tool image follow-ups AFTER all contiguous
    #    role="tool" messages for that turn.
    chat_prov = OpenAIChatCompletionsProvider(model="gpt-4o", api_key="sk-test")
    _ep, _hdrs, chat_payload = chat_prov._build_request(
        [
            {"role": "user", "content": "Run two tools"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "name": "bash", "arguments": {"command": "echo 1"}},
                    {"id": "call_2", "name": "bash", "arguments": {"command": "echo 2"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "bash",
                "content": [
                    {"type": "text", "text": "plot generated"},
                    {"type": "image", "media_type": "image/png", "data": "iVBORw0KGgo="},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "name": "bash",
                "content": "second tool done",
            },
        ],
        system_prompt="sys",
        tools=[],
    )
    roles = [m["role"] for m in chat_payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]
    assert chat_payload["messages"][3]["tool_call_id"] == "call_1"
    assert chat_payload["messages"][4]["tool_call_id"] == "call_2"
    assert chat_payload["messages"][5]["content"][0]["type"] == "image_url"

    # 2. I14: GeminiProvider generates unique call IDs across turns and coalesces adjacent
    #    same-role (`user` / `model`) contents entries.
    gem_prov = GeminiProvider(model="gemini-2.5-pro", api_key="gm-test")
    sample_resp = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"name": "bash", "args": {"command": "pwd"}}}]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
    }
    parsed_1 = gem_prov._parse_response(sample_resp)
    parsed_2 = gem_prov._parse_response(sample_resp)
    assert len(parsed_1.tool_calls) == 1 and len(parsed_2.tool_calls) == 1
    assert parsed_1.tool_calls[0].id != parsed_2.tool_calls[0].id
    assert parsed_1.tool_calls[0].id.startswith("gemini_call_")

    _g_ep, _g_hdrs, gem_payload = gem_prov._build_request(
        [
            {"role": "user", "content": "start"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": parsed_1.tool_calls[0].id,
                        "name": "bash",
                        "arguments": {"command": "a"},
                    },
                    {
                        "id": parsed_2.tool_calls[0].id,
                        "name": "bash",
                        "arguments": {"command": "b"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": parsed_1.tool_calls[0].id,
                "name": "bash",
                "content": "out-a",
            },
            {
                "role": "tool",
                "tool_call_id": parsed_2.tool_calls[0].id,
                "name": "bash",
                "content": "out-b",
            },
            {"role": "user", "content": "continue"},
        ],
        system_prompt="sys",
        tools=[],
    )
    gem_roles = [c["role"] for c in gem_payload["contents"]]
    assert gem_roles == ["user", "model", "user"]
    # Coalesced user entry contains both functionResponses + follow-up text part.
    assert len(gem_payload["contents"][2]["parts"]) == 3

    # 3. I14: ClaudeCodeAdapter reads nested `message.content` / `message.usage` and tracks
    #    cumulative `total_cost_usd` via max() rather than summing duplicates.
    tree = _make_lab_tree(sandbox_tmp_dir / "claude_stream_json")
    claude_stub = tree["worktree"] / "fake_claude.py"
    claude_stub.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "events = [\n"
        "    {\n"
        "        'type': 'assistant',\n"
        "        'message': {\n"
        "            'role': 'assistant',\n"
        "            'content': [{'type': 'text', 'text': 'nested claude answer'}],\n"
        "            'usage': {\n"
        "                'input_tokens': 30, 'cache_read_input_tokens': 5, 'output_tokens': 12\n"
        "            },\n"
        "        },\n"
        "        'total_cost_usd': 0.02,\n"
        "    },\n"
        "    {\n"
        "        'type': 'result',\n"
        "        'result': 'nested claude answer',\n"
        "        'total_cost_usd': 0.02,\n"
        "    },\n"
        "]\n"
        "for ev in events:\n"
        "    print(json.dumps(ev), flush=True)\n",
        encoding="utf-8",
    )
    claude_stub.chmod(0o755)

    claude_ctx = AgentContext(
        lab_id="lab-claude-stream",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        cli_binary=str(claude_stub),
    )
    res = ClaudeCodeAdapter().run_session(claude_ctx)
    assert res.status == "completed"
    assert res.final_text == "nested claude answer"
    assert res.tokens_in == 35
    assert res.tokens_cached == 5
    assert res.tokens_out == 12
    assert res.turns == 1
    assert res.api_cost_usd == pytest.approx(0.02)


def test_agy_adapter_forwards_model_sandbox_settings_path_and_parses_stream_json(
    sandbox_tmp_dir: Path,
) -> None:
    lab_root = sandbox_tmp_dir / "agy_full"
    tree = _make_lab_tree(lab_root)
    broker_sock = lab_root / "run" / "broker.sock"
    broker_sock.parent.mkdir(parents=True, exist_ok=True)
    broker_sock.touch()

    agy_stub = tree["worktree"] / "fake_agy.py"
    agy_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "path_head = os.environ.get('PATH', '').split(os.pathsep)[0]\n"
        "events = [\n"
        "    {'event': 'init', 'conversation_id': 'conv-1'},\n"
        "    {\n"
        "        'event': 'step_update',\n"
        "        'step_update': {\n"
        "            'step_index': 1,\n"
        "            'state': 'DONE',\n"
        "            'text_delta': 'step text',\n"
        "            'usage': {\n"
        "                'input_tokens': 100, 'output_tokens': 20, 'cache_read_tokens': 50\n"
        "            },\n"
        "        },\n"
        "    },\n"
        "    {\n"
        "        'event': 'result',\n"
        "        'result': {\n"
        "            'conversation_id': 'conv-1',\n"
        "            'status': 'SUCCESS',\n"
        "            'response': f'ok path={path_head}',\n"
        "            'usage': {\n"
        "                'input_tokens': 250, 'output_tokens': 45, 'cache_read_tokens': 120\n"
        "            },\n"
        "        },\n"
        "    },\n"
        "]\n"
        "for ev in events:\n"
        "    print(json.dumps(ev), flush=True)\n",
        encoding="utf-8",
    )
    agy_stub.chmod(0o755)

    ctx = AgentContext(
        lab_id="lab-agy-full",
        session_mode="episodic",
        phase="research",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        broker_sock=broker_sock,
        broker_token="tok-123",
        model="gemini-4-neon-xhigh",
        cli_binary=str(agy_stub),
    )

    agy = AgyAdapter()
    cmd = agy.build_command(ctx)
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "auto"
    assert "--dangerously-skip-permissions" in cmd
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "gemini-4-neon-xhigh"
    assert "--settings" in cmd
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings["allowNonWorkspaceAccess"] is False
    allow = settings["permissions"]["allow"]
    deny = settings["permissions"]["deny"]
    assert f"write_file({broker_sock.resolve()})" in allow
    assert f"read_file({tree['sealed'].resolve()})" in deny
    assert f"read_file({tree['host_state'].resolve()})" in deny

    # Default AgentContext (model=None) must NOT emit --model.
    default_ctx = AgentContext(
        lab_id="lab-agy-default",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        cli_binary=str(agy_stub),
    )
    assert "--model" not in agy.build_command(default_ctx)
    assert "--model" not in ClaudeCodeAdapter().build_command(default_ctx)
    assert "--model" not in CodexAdapter().build_command(default_ctx)
    assert "--model" in ClaudeCodeAdapter().build_command(ctx)
    assert "--model" in CodexAdapter().build_command(ctx)

    res = agy.run_session(ctx)
    assert res.status == "completed"
    assert res.final_text == f"ok path={Path(sys.executable).resolve().parent}"
    assert res.tokens_in == 250
    assert res.tokens_cached == 120
    assert res.tokens_out == 45
    assert res.turns == 1


def test_freehand_api_uses_system_prompt_override_without_double_wrapping(
    sandbox_tmp_dir: Path,
) -> None:
    tree = _make_lab_tree(sandbox_tmp_dir / "override")
    shared_dir = sandbox_tmp_dir / "override" / "shared_memory"
    shared_dir.mkdir(parents=True, exist_ok=True)
    findings = shared_dir / "findings.md"
    findings.write_text("# Shared Findings\n", encoding="utf-8")

    def done_responder(_entry: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        return 200, {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    # 1. Coordinator prompt override (default include_user_prompt=True) must NOT double-wrap
    #    with build_runtime_prompt, must NOT mention `weave eval`, and must NOT duplicate
    #    ctx.user_prompt in the first user turn.
    srv1, cap1, th1 = _start_mock_llm_server(done_responder)
    try:
        coord_ctx = AgentContext(
            lab_id="lab-coord-override",
            session_mode="episodic",
            phase="research",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            train_data_dir=tree["train_data"],
            records_dir=tree["records"],
            task_brief_path=tree["task_brief"],
            compute_docs_dir=tree["compute_docs"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv1.server_address[1]}/v1",
            api_key="sk-coord",
            user_prompt="Explore 3 diverse families.",
        )
        coord_prompt = build_coordinator_prompt(
            coord_ctx,
            round_id=0,
            target_branches=3,
            max_parallel_branches=2,
            shared_findings_path=findings,
            shared_eda_enabled=False,
        )
        coord_ctx.system_prompt_override = coord_prompt

        res1 = FreehandApiAdapter().run_session(coord_ctx)
        assert res1.status == "completed"
        sent_instructions = cap1[0]["body"]["instructions"]
        sent_user_turn = json.dumps(cap1[0]["body"]["input"])
        assert sent_instructions == coord_prompt.strip()
        assert sent_instructions.startswith("Weave portfolio coordinator")
        assert "Weave research environment for lab" not in sent_instructions
        assert "weave eval" not in sent_instructions
        assert "weave exec --backend local" not in sent_instructions
        assert sent_instructions.count("Explore 3 diverse families.") == 1
        assert "Explore 3 diverse families." not in sent_user_turn
    finally:
        srv1.shutdown()
        srv1.server_close()
        th1.join(timeout=2.0)

    # 2. Coordinator prompt override with include_user_prompt=False sends user_prompt in user turn.
    tree2 = _make_lab_tree(sandbox_tmp_dir / "override_split")
    srv2, cap2, th2 = _start_mock_llm_server(done_responder)
    try:
        coord_split_ctx = AgentContext(
            lab_id="lab-coord-split",
            session_mode="episodic",
            phase="research",
            worktree_dir=tree2["worktree"],
            host_state_dir=tree2["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv2.server_address[1]}/v1",
            api_key="sk-coord-split",
            user_prompt="Keep families orthogonal.",
        )
        coord_split_ctx.system_prompt_override = build_coordinator_prompt(
            coord_split_ctx,
            round_id=0,
            target_branches=2,
            max_parallel_branches=2,
            include_user_prompt=False,
        )
        res2 = FreehandApiAdapter().run_session(coord_split_ctx)
        assert res2.status == "completed"
        assert "Keep families orthogonal." not in cap2[0]["body"]["instructions"]
        assert "Keep families orthogonal." in json.dumps(cap2[0]["body"]["input"])
    finally:
        srv2.shutdown()
        srv2.server_close()
        th2.join(timeout=2.0)

    # 3. Branch worker override composes build_runtime_prompt + Portfolio branch scope ONCE.
    tree3 = _make_lab_tree(sandbox_tmp_dir / "override_branch")
    srv3, cap3, th3 = _start_mock_llm_server(done_responder)
    try:
        branch_ctx = AgentContext(
            lab_id="lab-branch-override",
            session_mode="continuous",
            phase="research",
            worktree_dir=tree3["worktree"],
            host_state_dir=tree3["host_state"],
            sandbox=BwrapSandbox(use_cgroups=False),
            provider="openai",
            model="gpt-5-mini",
            api_base=f"http://127.0.0.1:{srv3.server_address[1]}/v1",
            api_key="sk-branch",
            branch_id="b1_dilated",
            user_prompt="Focus on dilated residual blocks.",
        )
        branch = BranchRecord(
            branch_id="b1_dilated",
            lab_id="lab-branch-override",
            display_name="Dilated CNN",
            architecture_family="dilated_conv",
            hypothesis="Wide receptive field improves long-range predictions.",
            state=BranchState.ACTIVE,
        )
        alloc = RoundAllocation(
            round_id=1,
            branch_id="b1_dilated",
            budget_cap=20.0,
            eval_cap=3,
            directives="Benchmark dilation schedules.",
        )
        branch_ctx.system_prompt_override = build_branch_prompt(
            branch_ctx,
            branch=branch,
            allocation=alloc,
            shared_findings_path=findings,
        )
        res3 = FreehandApiAdapter().run_session(branch_ctx)
        assert res3.status == "completed"
        b_instructions = cap3[0]["body"]["instructions"]
        assert b_instructions.count("Weave research environment for lab") == 1
        assert b_instructions.count("Portfolio branch scope:") == 1
        assert "Focus on dilated residual blocks." not in b_instructions
        assert "Focus on dilated residual blocks." in json.dumps(cap3[0]["body"]["input"])
    finally:
        srv3.shutdown()
        srv3.server_close()
        th3.join(timeout=2.0)


def test_build_zone2_mounts_shared_memory_and_branch_memory_dirs_read_only(
    sandbox_tmp_dir: Path,
) -> None:
    lab_root = sandbox_tmp_dir / "z2_portfolio"
    tree = _make_lab_tree(lab_root)
    shared_memory = lab_root / "shared_memory"
    shared_memory.mkdir()
    (shared_memory / "findings.md").write_text("# Shared Findings\n", encoding="utf-8")

    b1_mem = lab_root / "branches" / "b1_cnn" / "worktree" / "memory"
    b2_mem = lab_root / "branches" / "b2_unet" / "worktree" / "memory"
    b1_mem.mkdir(parents=True)
    b2_mem.mkdir(parents=True)
    (b1_mem / "notes.md").write_text("b1 notes\n", encoding="utf-8")
    (b2_mem / "notes.md").write_text("b2 notes\n", encoding="utf-8")

    symlink_target = lab_root / "sealed"
    b3_symlink = lab_root / "branches" / "b3_sym" / "worktree" / "memory"
    b3_symlink.parent.mkdir(parents=True)
    b3_symlink.symlink_to(symlink_target)
    missing_mem = lab_root / "branches" / "b4_missing" / "worktree" / "memory"

    ctx = AgentContext(
        lab_id="z2-portfolio",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        shared_memory_dir=shared_memory,
        branch_memory_dirs={
            "b2_unet": b2_mem,
            "b1_cnn": b1_mem,
            "b3_sym": b3_symlink,
            "b4_missing": missing_mem,
        },
    )

    mounts = build_zone2_mounts(ctx)
    by_target = {m.container_path: m for m in mounts}
    assert "/lab/shared_memory" in by_target
    assert by_target["/lab/shared_memory"].host_path == shared_memory.resolve()
    assert by_target["/lab/shared_memory"].read_only is True

    assert "/lab/branches/b1_cnn/memory" in by_target
    assert by_target["/lab/branches/b1_cnn/memory"].host_path == b1_mem.resolve()
    assert by_target["/lab/branches/b1_cnn/memory"].read_only is True

    assert "/lab/branches/b2_unet/memory" in by_target
    assert by_target["/lab/branches/b2_unet/memory"].host_path == b2_mem.resolve()
    assert by_target["/lab/branches/b2_unet/memory"].read_only is True

    # Symlinked and non-existent memory dirs must NOT be mounted.
    assert "/lab/branches/b3_sym/memory" not in by_target
    assert "/lab/branches/b4_missing/memory" not in by_target

    # Deterministic sorted mount ordering for branch_memory_dirs.
    branch_mount_targets = [
        m.container_path for m in mounts if m.container_path.startswith("/lab/branches/")
    ]
    assert branch_mount_targets == [
        "/lab/branches/b1_cnn/memory",
        "/lab/branches/b2_unet/memory",
    ]

    # Symlinked shared_memory_dir must NOT be mounted.
    shared_link = lab_root / "shared_link"
    shared_link.symlink_to(symlink_target)
    symlink_shared_ctx = AgentContext(
        lab_id="z2-symlink-shared",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        shared_memory_dir=shared_link,
    )
    assert all(
        m.container_path != "/lab/shared_memory" for m in build_zone2_mounts(symlink_shared_ctx)
    )

    # Path-traversal branch_id must fail closed.
    bad_branch_ctx = AgentContext(
        lab_id="z2-bad-bid",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        branch_memory_dirs={"../sealed": b1_mem},
    )
    with pytest.raises(ValueError, match="branch_id"):
        build_zone2_mounts(bad_branch_ctx)

    with pytest.raises(ValueError, match="branch_id"):
        AgentContext(
            lab_id="z2-bad-ctx-bid",
            session_mode="episodic",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            branch_id="../escape",
        )

    # Live Zone 2 bwrap verification: mounted paths are readable and strictly read-only.
    sandbox = BwrapSandbox(use_cgroups=False)
    assert sandbox.is_available()
    from weave.agents.base import build_zone2_sandbox_spec

    spec = build_zone2_sandbox_spec(
        ctx,
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\n"
                "assert Path('/lab/shared_memory/findings.md').read_text() == "
                "'# Shared Findings\\n'\n"
                "assert Path('/lab/branches/b1_cnn/memory/notes.md').read_text() == 'b1 notes\\n'\n"
                "targets = ('/lab/shared_memory/tamper.md', "
                "'/lab/branches/b1_cnn/memory/tamper.md')\n"
                "for p in targets:\n"
                "    try:\n"
                "        Path(p).write_text('x')\n"
                "        raise AssertionError(f'expected EROFS for {p}')\n"
                "    except OSError:\n"
                "        pass\n"
                "print('ZONE2_RO_PORTFOLIO_MOUNTS_OK')\n"
            ),
        ],
    )
    run_res = sandbox.run(spec, timeout_s=15.0)
    assert run_res.returncode == 0, run_res.stderr.decode("utf-8", errors="replace")
    assert b"ZONE2_RO_PORTFOLIO_MOUNTS_OK" in run_res.stdout


def test_infer_zone1_lab_home_resolves_explicit_single_branch_and_portfolio_branch_worktree(
    sandbox_tmp_dir: Path,
) -> None:
    lab_home = sandbox_tmp_dir / "portfolio_infer"
    (lab_home / "sealed").mkdir(parents=True)
    single_wt = lab_home / "worktree"
    single_wt.mkdir()
    b1_wt = lab_home / "branches" / "b1" / "worktree"
    b1_wt.mkdir(parents=True)
    state_dir = lab_home / "agent_state" / "branches" / "b1"
    state_dir.mkdir(parents=True)

    # 1. Explicit ctx.lab_home wins unconditionally.
    custom_home = sandbox_tmp_dir / "explicit_lab_home"
    custom_home.mkdir()
    ctx_explicit = AgentContext(
        lab_id="lab-explicit",
        session_mode="episodic",
        worktree_dir=b1_wt,
        host_state_dir=state_dir,
        lab_home=custom_home,
    )
    assert _infer_zone1_lab_home(ctx_explicit) == custom_home.resolve()

    # 2. Single-branch <lab_home>/worktree resolves lab_home.
    ctx_single = AgentContext(
        lab_id="lab-single",
        session_mode="episodic",
        worktree_dir=single_wt,
        host_state_dir=state_dir,
    )
    assert _infer_zone1_lab_home(ctx_single) == lab_home.resolve()

    # 3. Portfolio <lab_home>/branches/b1/worktree resolves lab_home without broker_sock/records.
    ctx_branch = AgentContext(
        lab_id="lab-branch",
        session_mode="episodic",
        worktree_dir=b1_wt,
        host_state_dir=state_dir,
        branch_id="b1",
    )
    assert _infer_zone1_lab_home(ctx_branch) == lab_home.resolve()


def test_tier_b_agy_settings_and_readable_dirs_isolate_branches_and_coordinator(
    sandbox_tmp_dir: Path,
) -> None:
    lab_home = sandbox_tmp_dir / "portfolio_tier_b"
    (lab_home / "sealed").mkdir(parents=True)
    (lab_home / "sealed" / "val_labels.tsv").write_text("id\ty\n1\t0.5\n", encoding="utf-8")
    base_wt = lab_home / "worktree"
    base_wt.mkdir()
    shared_memory = lab_home / "shared_memory"
    shared_memory.mkdir()
    (shared_memory / "findings.md").write_text("# Shared Brief\n", encoding="utf-8")

    b1_wt = lab_home / "branches" / "b1" / "worktree"
    b1_mem = b1_wt / "memory"
    b1_mem.mkdir(parents=True)
    (b1_mem / "notes.md").write_text("b1 notes\n", encoding="utf-8")

    b2_dir = lab_home / "branches" / "b2"
    b2_mem = b2_dir / "worktree" / "memory"
    b2_mem.mkdir(parents=True)
    (b2_mem / "notes.md").write_text("b2 notes\n", encoding="utf-8")

    b3_dir = lab_home / "branches" / "b3"
    (b3_dir / "worktree").mkdir(parents=True)

    b1_state = lab_home / "agent_state" / "branches" / "b1" / "r01_ep0001"
    b1_state.mkdir(parents=True)
    coord_state = lab_home / "agent_state" / "coordinator" / "r01_ep0002"
    coord_state.mkdir(parents=True)
    records_dir = lab_home / "sanitized_records"
    records_dir.mkdir()

    # 1. Branch worker (b1): denies sibling branches (b2, b3), canonical base worktree,
    #    agent_state/{branches,coordinator}, and writes to shared_memory while allowing reads
    #    of shared_memory and exposing shared_memory via _collect_readable_lab_dirs.
    branch_ctx = AgentContext(
        lab_id="portfolio-tier-b",
        session_mode="episodic",
        worktree_dir=b1_wt,
        host_state_dir=b1_state,
        records_dir=records_dir,
        branch_id="b1",
        shared_memory_dir=shared_memory,
    )
    branch_readable = _collect_readable_lab_dirs(branch_ctx)
    assert b1_wt.resolve() in branch_readable
    assert shared_memory.resolve() in branch_readable
    assert base_wt.resolve() not in branch_readable
    assert b2_dir.resolve() not in branch_readable
    assert b2_mem.resolve() not in branch_readable

    branch_settings = json.loads(_build_agy_settings_json(branch_ctx))
    b_allow = branch_settings["permissions"]["allow"]
    b_deny = branch_settings["permissions"]["deny"]
    lab_resolved = lab_home.resolve()
    assert f"read_file({shared_memory.resolve()})" in b_allow
    assert f"write_file({shared_memory.resolve()})" in b_deny
    assert f"read_file({shared_memory.resolve()})" not in b_deny
    assert f"read_file({base_wt.resolve()})" in b_deny
    assert f"write_file({base_wt.resolve()})" in b_deny
    assert f"read_file({b2_dir.resolve()})" in b_deny
    assert f"write_file({b2_dir.resolve()})" in b_deny
    assert f"read_file({(lab_resolved / 'git')})" in b_deny
    assert f"write_file({(lab_resolved / 'git')})" in b_deny
    assert f"read_file({(lab_resolved / 'git_meta.json')})" in b_deny
    assert f"write_file({(lab_resolved / 'git_meta.json')})" in b_deny
    assert f"read_file({(lab_resolved / 'branches' / 'b1' / 'gitdir.txt')})" in b_deny
    assert f"write_file({(lab_resolved / 'branches' / 'b1' / 'gitdir.txt')})" in b_deny
    assert f"write_file({b1_wt.resolve() / '.git'})" in b_deny
    assert f"read_file({b3_dir.resolve()})" in b_deny
    assert f"write_file({b3_dir.resolve()})" in b_deny
    assert f"read_file({lab_resolved / 'agent_state'})" in b_deny
    assert f"read_file({lab_resolved / 'agent_state' / 'branches'})" in b_deny
    assert f"read_file({lab_resolved / 'agent_state' / 'coordinator'})" in b_deny
    assert f"read_file({lab_resolved / 'sealed'})" in b_deny
    # Must NEVER deny the branch's own directory or worktree.
    assert f"read_file({(lab_resolved / 'branches' / 'b1')})" not in b_deny
    assert f"write_file({(lab_resolved / 'branches' / 'b1')})" not in b_deny
    assert f"write_file({b1_wt.resolve()})" not in b_deny

    # 2. Coordinator (branch_id=None): exposes shared_memory and existing branch_memory_dirs
    #    via _collect_readable_lab_dirs and allow rules, while denying writes outside base worktree.
    b_symlink_mem = lab_home / "branches" / "b3" / "worktree" / "memory"
    b_symlink_mem.symlink_to(lab_home / "sealed")
    coord_ctx = AgentContext(
        lab_id="portfolio-tier-b",
        session_mode="episodic",
        worktree_dir=base_wt,
        host_state_dir=coord_state,
        records_dir=records_dir,
        lab_home=lab_home,
        shared_memory_dir=shared_memory,
        branch_memory_dirs={
            "b1": b1_mem,
            "b2": b2_mem,
            "b3": b_symlink_mem,
            "b4": lab_home / "branches" / "b4" / "worktree" / "memory",
        },
    )
    coord_readable = _collect_readable_lab_dirs(coord_ctx)
    assert base_wt.resolve() in coord_readable
    assert shared_memory.resolve() in coord_readable
    assert b1_mem.resolve() in coord_readable
    assert b2_mem.resolve() in coord_readable
    assert (lab_home / "sealed").resolve() not in coord_readable

    coord_settings = json.loads(_build_agy_settings_json(coord_ctx))
    c_allow = coord_settings["permissions"]["allow"]
    c_deny = coord_settings["permissions"]["deny"]
    assert f"read_file({shared_memory.resolve()})" in c_allow
    assert f"read_file({b1_mem.resolve()})" in c_allow
    assert f"read_file({b2_mem.resolve()})" in c_allow
    assert f"read_file({(lab_home / 'sealed').resolve()})" not in c_allow
    assert f"write_file({shared_memory.resolve()})" in c_deny
    assert f"write_file({(lab_resolved / 'branches')})" in c_deny
    assert f"write_file({b1_mem.resolve()})" in c_deny
    assert f"write_file({b2_mem.resolve()})" in c_deny
    assert f"write_file({records_dir.resolve()})" in c_deny
    assert f"read_file({b1_mem.resolve()})" not in c_deny
    assert f"read_file({shared_memory.resolve()})" not in c_deny
    assert f"write_file({base_wt.resolve()})" not in c_deny

    # Verify AgyAdapter.build_command includes shared_memory and branch_memory_dirs via --add-dir.
    coord_cmd = AgyAdapter().build_command(coord_ctx)
    coord_add_dirs = [
        coord_cmd[i + 1] for i, tok in enumerate(coord_cmd) if tok == "--add-dir"
    ]
    assert str(shared_memory.resolve()) in coord_add_dirs
    assert str(b1_mem.resolve()) in coord_add_dirs
    assert str(b2_mem.resolve()) in coord_add_dirs


def test_zone2_git_pointer_overmount_and_tier_b_allowlisted_env_and_ro_docs(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C1/H7: Zone 2 `.git` overmount, allowlisted `build_host_cli_env`, and RO lab dirs."""
    import weave as weave_pkg
    from weave.agents.base import build_host_cli_env, build_zone2_sandbox_spec

    # 1. Zone 2 `/workspace/.git` read-only `/dev/null` overmount when `.git` is a regular file.
    lab_git = sandbox_tmp_dir / "zone2_git_overmount"
    tree = _make_lab_tree(lab_git)
    git_pointer = tree["worktree"] / ".git"
    git_pointer.write_text("gitdir: /host/zone1/git\n", encoding="utf-8")

    ctx_git = AgentContext(
        lab_id="lab-git-overmount",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        sandbox=BwrapSandbox(use_cgroups=False),
    )
    mounts = build_zone2_mounts(ctx_git)
    git_overmounts = [m for m in mounts if m.container_path == "/workspace/.git"]
    assert len(git_overmounts) == 1
    assert git_overmounts[0].host_path == Path("/dev/null")
    assert git_overmounts[0].read_only is True

    # Live bwrap check: /workspace/.git cannot be modified or deleted inside Zone 2.
    spec = build_zone2_sandbox_spec(
        ctx_git,
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\n"
                "p = Path('/workspace/.git')\n"
                "try:\n"
                "    p.unlink()\n"
                "    raise AssertionError('expected EBUSY/EROFS on unlink /workspace/.git')\n"
                "except OSError:\n"
                "    pass\n"
                "Path('/workspace/allowed.txt').write_text('ok', encoding='utf-8')\n"
                "print('GIT_OVERMOUNT_OK')\n"
            ),
        ],
    )
    sb_res = BwrapSandbox(use_cgroups=False).run(spec, timeout_s=15.0)
    assert sb_res.returncode == 0, sb_res.stderr.decode("utf-8", errors="replace")
    assert b"GIT_OVERMOUNT_OK" in sb_res.stdout
    assert git_pointer.read_text(encoding="utf-8") == "gitdir: /host/zone1/git\n"

    # Symlinked or directory `.git` is NOT overmounted with /dev/null.
    dir_git_tree = _make_lab_tree(sandbox_tmp_dir / "zone2_git_dir")
    (dir_git_tree["worktree"] / ".git").mkdir()
    ctx_dir_git = AgentContext(
        lab_id="lab-dir-git",
        session_mode="episodic",
        worktree_dir=dir_git_tree["worktree"],
        host_state_dir=dir_git_tree["host_state"],
    )
    assert not any(m.container_path == "/workspace/.git" for m in build_zone2_mounts(ctx_dir_git))

    sym_git_tree = _make_lab_tree(sandbox_tmp_dir / "zone2_git_sym")
    (sym_git_tree["worktree"] / ".git").symlink_to(tree["sealed"])
    ctx_sym_git = AgentContext(
        lab_id="lab-sym-git",
        session_mode="episodic",
        worktree_dir=sym_git_tree["worktree"],
        host_state_dir=sym_git_tree["host_state"],
    )
    assert not any(m.container_path == "/workspace/.git" for m in build_zone2_mounts(ctx_sym_git))

    # 2. Per-harness allowlist in `build_host_cli_env` scrubs unrelated secrets.
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA_TEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-test")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("GH_TOKEN", "gho_secret")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-host")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-host")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-host")

    env_claude = build_host_cli_env(ctx_git, harness="claude")
    assert env_claude.get("ANTHROPIC_API_KEY") == "sk-ant-host"
    for forbidden in (
        "SSH_AUTH_SOCK",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "HF_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
    ):
        assert forbidden not in env_claude

    env_codex = build_host_cli_env(ctx_git, harness="codex")
    assert env_codex.get("OPENAI_API_KEY") == "sk-openai-host"
    assert "ANTHROPIC_API_KEY" not in env_codex
    assert "GEMINI_API_KEY" not in env_codex

    env_agy = build_host_cli_env(ctx_git, harness="agy")
    assert env_agy.get("GEMINI_API_KEY") == "gm-host"
    assert "OPENAI_API_KEY" not in env_agy
    assert "ANTHROPIC_API_KEY" not in env_agy

    # Live Tier B CLI subprocess receives scrubbed allowlisted env via harness=self.name.
    env_stub = tree["worktree"] / "env_probe_claude.py"
    env_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        "leaked = [k for k in ('SSH_AUTH_SOCK','AWS_ACCESS_KEY_ID','GITHUB_TOKEN','GH_TOKEN',"
        "'HF_TOKEN','OPENAI_API_KEY','GEMINI_API_KEY') if k in os.environ]\n"
        "assert not leaked, f'Leaked env vars: {leaked}'\n"
        "assert os.environ.get('ANTHROPIC_API_KEY') == 'sk-ant-host'\n"
        "print(json.dumps({'type': 'result', 'result': 'ENV_ALLOWLIST_OK'}), flush=True)\n",
        encoding="utf-8",
    )
    env_stub.chmod(0o755)
    claude_res = ClaudeCodeAdapter().run_session(
        AgentContext(
            lab_id="lab-env-probe",
            session_mode="episodic",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            cli_binary=str(env_stub),
        )
    )
    assert claude_res.status == "completed"
    assert claude_res.final_text == "ENV_ALLOWLIST_OK"

    # 3. Direct AgentContext with `src/weave/*` docs skips adding package dirs via `--add-dir`,
    #    and `_build_agy_settings_json` write-denies parent dirs of brief/docs files + `ro_docs`.
    weave_pkg_dir = Path(weave_pkg.__file__).resolve().parent
    pkg_brief = weave_pkg_dir / "tasks" / "seq2function" / "brief.md"
    pkg_docs = weave_pkg_dir / "connectors" / "docs"
    if pkg_brief.is_file() and pkg_docs.is_dir():
        direct_ctx = AgentContext(
            lab_id="lab-direct-pkg-docs",
            session_mode="episodic",
            worktree_dir=tree["worktree"],
            host_state_dir=tree["host_state"],
            task_brief_path=pkg_brief,
            compute_docs_dir=pkg_docs,
        )
        readable_direct = _collect_readable_lab_dirs(direct_ctx)
        assert pkg_brief.parent.resolve() not in readable_direct
        assert pkg_docs.resolve() not in readable_direct

    ro_docs_brief = sandbox_tmp_dir / "zone2_git_overmount" / "ro_docs" / "task" / "brief.md"
    ro_docs_compute = sandbox_tmp_dir / "zone2_git_overmount" / "ro_docs" / "compute" / "README.md"
    ro_docs_brief.parent.mkdir(parents=True, exist_ok=True)
    ro_docs_compute.parent.mkdir(parents=True, exist_ok=True)
    ro_docs_brief.write_text("# Brief\n", encoding="utf-8")
    ro_docs_compute.write_text("# Docs\n", encoding="utf-8")
    ro_ctx = AgentContext(
        lab_id="lab-ro-docs-deny",
        session_mode="episodic",
        worktree_dir=tree["worktree"],
        host_state_dir=tree["host_state"],
        lab_home=lab_git,
        train_data_dir=tree["train_data"],
        records_dir=tree["records"],
        task_brief_path=ro_docs_brief,
        compute_docs_dir=ro_docs_compute,
    )
    ro_settings = json.loads(_build_agy_settings_json(ro_ctx))
    ro_deny = ro_settings["permissions"]["deny"]
    assert f"write_file({(lab_git / 'ro_docs').resolve()})" in ro_deny
    assert f"write_file({ro_docs_brief.parent.resolve()})" in ro_deny
    assert f"write_file({ro_docs_compute.parent.resolve()})" in ro_deny
    assert f"write_file({tree['train_data'].resolve()})" in ro_deny
    assert f"write_file({tree['records'].resolve()})" in ro_deny


