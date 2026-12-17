"""Run one prompt through Claude (claude -p) or Codex (codex exec) and keep the evidence.

Each run starts in its own empty folder outside the repository, so the model cannot
see CLAUDE.md, the code or the data -- only the prompt. The script saves, under --out:
  response.md   the model's final answer, verbatim
  prompt_sent.md  the exact text sent (placeholders filled)
  log.jsonl     the CLI's raw JSON event stream
  meta.json     CLI version, model, exact command, timing, and tool/web usage counted from the log

With --mode toolfree (default) the run must not use any tool; the script exits with an
error if the log shows a tool call, a shell command, a file change or a web search.
With --mode tools, files given by --file are copied into the run folder and the model may
run code there (used for the "code allowed" direct-prediction run).

Usage:
  uv run --no-sync python scripts/llm_run.py --llm claude --prompt prompts/00_discovery/prompt.md \
      --out prompts/00_discovery/claude
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

MODELS = {"claude": "claude-opus-5-5", "codex": "gpt-6.1-sol"}
CODEX_EFFORT = "medium"
RUN_ROOT = Path(tempfile.gettempdir()) / "comp333_llm_runs"


def cli(name: str) -> str:
    path = shutil.which(name)
    if not path:
        sys.exit(f"{name} CLI not found on PATH")
    return path


def version(exe: str) -> str:
    return subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def claude_cmd(exe: str, mode: str) -> list[str]:
    cmd = [exe, "-p", "--model", MODELS["claude"], "--output-format", "stream-json", "--verbose",
           "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
    if mode == "toolfree":
        cmd += ["--tools", ""]
    else:  # code allowed: shell + file tools, started in the run folder (not confined to it)
        cmd += ["--tools", "default", "--permission-mode", "acceptEdits",
                "--allowedTools", "Bash", "PowerShell", "Read", "Write", "Edit", "Glob", "Grep",
                "--disallowedTools", "WebFetch", "WebSearch"]
    return cmd


def codex_cmd(exe: str, mode: str, run_dir: Path) -> list[str]:
    common = [exe, "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
              "--disable", "apps", "-m", MODELS["codex"], "-c", f"model_reasoning_effort={CODEX_EFFORT}",
              "-c", "web_search=disabled"]
    if mode == "toolfree":   # read-only sandbox, every approval request refused
        return common + ["-c", "approval_policy=never", "--sandbox", "read-only", "-C", str(run_dir), "-"]
    # code allowed: workspace-write sandbox, approval requests reviewed automatically (--approve-for-me)
    return common + ["--approve-for-me", "-C", str(run_dir), "-"]


def parse_claude(events: list[dict]) -> tuple[str, dict]:
    texts, tools, model, init_tools = [], [], None, None
    for e in events:
        if e.get("type") == "system" and e.get("subtype") == "init":
            model, init_tools = e.get("model"), e.get("tools")
        elif e.get("type") == "assistant":
            for c in e["message"]["content"]:
                if c.get("type") == "text":
                    texts.append(c["text"])
                elif c.get("type") in ("tool_use", "server_tool_use"):
                    tools.append(c.get("name"))
        elif e.get("type") == "result" and e.get("result"):
            final = e["result"]
            return final, dict(model_reported=model, tools_available=init_tools, tool_calls=tools)
    return (texts[-1] if texts else ""), dict(model_reported=model, tools_available=init_tools, tool_calls=tools)


def parse_codex(events: list[dict]) -> tuple[str, dict]:
    messages, tools, usage = [], [], None
    for e in events:
        item = e.get("item") or {}
        if e.get("type") == "item.completed":
            kind = item.get("type")
            if kind == "agent_message":
                messages.append(item.get("text", ""))
            elif kind not in ("reasoning",):
                tools.append(kind)
        if e.get("type") == "turn.completed":
            usage = e.get("usage")
    return (messages[-1] if messages else ""), dict(tool_calls=tools, usage=usage)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=MODELS, required=True)
    ap.add_argument("--prompt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["toolfree", "tools"], default="toolfree")
    ap.add_argument("--file", type=Path, action="append", default=[], help="file copied into the run folder")
    ap.add_argument("--name", default="response", help="basename for the saved files (response, critique_of_codex, ...)")
    ap.add_argument("--fill", action="append", default=[], metavar="KEY=FILE",
                    help="replace {{KEY}} in the prompt with the contents of FILE")
    args = ap.parse_args()

    prompt = args.prompt.read_text(encoding="utf-8")
    for spec in args.fill:
        key, path = spec.split("=", 1)
        prompt = prompt.replace("{{" + key + "}}", Path(path).read_text(encoding="utf-8").strip())
    if "{{" in prompt:
        sys.exit("unfilled placeholder in prompt")
    RUN_ROOT.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.llm}_{datetime.now():%Y%m%d_%H%M%S}_", dir=RUN_ROOT))
    for f in args.file:
        shutil.copy(f, run_dir / f.name)

    exe = cli(args.llm)
    cmd = claude_cmd(exe, args.mode) if args.llm == "claude" else codex_cmd(exe, args.mode, run_dir)
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=run_dir)
    seconds = round(time.time() - t0, 1)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    response, info = (parse_claude if args.llm == "claude" else parse_codex)(events)

    # Decide whether the run is valid BEFORE saving, so a bad run never replaces a good answer.
    problems = []
    if proc.returncode != 0 or not response.strip():
        problems.append(f"run failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    if any(e.get("type") == "result" and e.get("is_error") for e in events):
        problems.append("the CLI reported an error result")
    if args.mode == "toolfree" and (info["tool_calls"] or info.get("tools_available")):
        problems.append(f"tool-free run had tools: used {info['tool_calls']}, available {info.get('tools_available')}")
    if problems:
        args.name += ".failed"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.md").write_text(response.strip() + "\n", encoding="utf-8")
    (args.out / f"{args.name}.prompt_sent.md").write_text(prompt, encoding="utf-8")
    (args.out / f"{args.name}.log.jsonl").write_text(proc.stdout, encoding="utf-8")
    meta = dict(
        llm=args.llm, model=MODELS[args.llm],
        reasoning_effort=CODEX_EFFORT if args.llm == "codex" else None,
        cli_version=version(exe), mode=args.mode, prompt_file=args.prompt.as_posix(), fills=args.fill,
        files_given=[f.name for f in args.file],
        command=[Path(cmd[0]).name] + ["<empty run folder>" if c == str(run_dir) else c for c in cmd[1:]],
        started_utc=datetime.fromtimestamp(t0, timezone.utc).isoformat(timespec="seconds"), seconds=seconds,
        exit_code=proc.returncode, **info,
    )
    (args.out / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if args.mode == "tools" and not problems:   # keep what the model produced in its folder (scripts, predictions)
        given = {f.name for f in args.file}
        keep = args.out / f"{args.name}_files"
        for f in run_dir.iterdir():
            if f.is_file() and f.name not in given and f.stat().st_size < 5_000_000:
                keep.mkdir(exist_ok=True)
                shutil.copy(f, keep / f.name)
    print(f"{args.llm}: {len(response)} chars in {seconds}s, tool calls: {len(info['tool_calls'])}"
          if args.mode == "tools" else f"{args.llm}: {len(response)} chars in {seconds}s, tool calls: "
          f"{info['tool_calls'] or 'none'}")
    if problems:
        sys.exit("\n".join(problems) + f"\nsaved as {args.name}.* for inspection")


if __name__ == "__main__":
    main()
