"""``agentmark`` CLI — a lightweight standalone runner.

    agentmark run examples/banking_agents.py [--junit out.xml] [-v]

It imports the given Python file and runs every module-level ``Scenario`` it
finds (also unpacking lists/tuples of Scenarios), then prints a report and exits
non-zero if any scenario failed — so it drops straight into CI.

Scenarios are just objects, so you can equally run them under pytest:
    ``assert run_scenario(my_scenario).passed``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

from .runner import Scenario, evaluate
from .report import print_report, to_junit


def _load_scenarios(path: str) -> list[Scenario]:
    spec = importlib.util.spec_from_file_location("_agentmark_target", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_agentmark_target"] = module
    spec.loader.exec_module(module)

    found: list[Scenario] = []
    seen: set[int] = set()
    for value in vars(module).values():
        candidates = value if isinstance(value, (list, tuple)) else [value]
        for c in candidates:
            if isinstance(c, Scenario) and id(c) not in seen:
                seen.add(id(c))
                found.append(c)
    return found


def _cmd_run(args: argparse.Namespace) -> int:
    if not os.path.exists(args.path):
        print(f"no such file: {args.path}", file=sys.stderr)
        return 2
    scenarios = _load_scenarios(args.path)
    if not scenarios:
        print(f"no Scenario objects found in {args.path}", file=sys.stderr)
        return 2

    reports = [evaluate(s) for s in scenarios]
    print_report(reports, verbose=args.verbose, color=not args.no_color)

    if args.junit:
        with open(args.junit, "w") as f:
            f.write(to_junit(reports))
        print(f"\nwrote JUnit report to {args.junit}")

    return 1 if any(not r.passed for r in reports) else 0


def _cmd_gen(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict
    from .generate import AgentSpec, generate_scenarios, tool_coverage

    if args.spec.endswith(".py"):
        spec_mod = importlib.util.spec_from_file_location("_agentmark_spec", args.spec)
        module = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(module)
        spec = getattr(module, "agent_spec", None)
        if spec is None:
            print(f"{args.spec} must define `agent_spec = AgentSpec(...)`",
                  file=sys.stderr)
            return 2
    else:
        with open(args.spec) as f:
            spec = AgentSpec(**json.load(f))

    print(f"Generating {args.count} scenarios for '{spec.name}'…")
    scenarios = generate_scenarios(spec, n=args.count)
    for s in scenarios:
        print(f"  [{s.category}] {s.id} — {s.description}")

    if args.coverage:
        cov = tool_coverage(spec, scenarios)
        print(f"\ntool coverage: {len(cov['covered'])}/"
              f"{len(cov['covered']) + len(cov['missing'])} "
              f"covered={cov['covered']} missing={cov['missing']}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump([asdict(s) for s in scenarios], f, indent=2, ensure_ascii=False)
        print(f"\nwrote {len(scenarios)} scenarios to {args.out}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    from .orchestrator import run_scenarios
    from .store import open_store

    scenarios = _load_scenarios(args.path)
    if not scenarios:
        print(f"no Scenario objects found in {args.path}", file=sys.stderr)
        return 2
    if args.runs:
        for s in scenarios:
            s.runs = args.runs
    store = open_store(args.db) if not args.no_store else None
    label = args.suite or os.path.basename(args.path)

    def progress(done, total, res):
        mark = "ok " if res.ok else "ERR"
        tag = "PASS" if (res.report and res.report.passed) else "FAIL"
        print(f"  [{done}/{total}] {mark} {tag}  {res.key}", flush=True)

    res = run_scenarios(scenarios, store=store, suite=label,
                        max_workers=args.workers, max_retries=args.retries,
                        on_progress=progress, resume=args.resume)
    dist = res.distribution
    print(f"\n{res.passed_reports}/{len(res.reports)} scenarios passed "
          f"({res.pass_rate:.0%}), {res.total_runs} runs, "
          f"{res.errored} errored, {res.skipped} skipped")
    if store is not None:
        print(f"stored batch {res.batch_id} (suite={label}) → "
              f"see the dashboard /history and /failures")
    return 1 if (res.failed_reports or res.errored) else 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest_file
    from .store import open_store

    store = open_store(args.db)
    res = ingest_file(args.path, store=store, scenario_id=args.id,
                      suite=args.suite, persist=not args.no_store)
    tag = "PASS" if res.passed else "FAIL"
    stored = f" → stored (batch {res.batch_id}, source=live)" if res.stored else ""
    print(f"{tag}  {res.report.scenario_id}  "
          f"[{len(res.trace.turns)} turns]{stored}")
    return 0 if res.passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from .web import serve
    serve(host=args.host, port=args.port, suites=args.suites, db=args.db)
    return 0


def _cmd_voice_serve(args: argparse.Namespace) -> int:
    from .studio import serve
    serve(host=args.host, port=args.port)
    return 0


def _cmd_voice_chat(args: argparse.Namespace) -> int:
    import asyncio

    from .voice_chat import chat
    from .audio import NoiseConfig
    from .tts import VoiceProfile
    from .config import get_settings
    from .store import open_store

    s = get_settings()
    voice = VoiceProfile(language_code=args.language or s.tts_language,
                         name=args.voice or s.tts_voice,
                         speaking_rate=args.speaking_rate, pitch=args.pitch)
    noise = NoiseConfig(kind=args.noise, snr_db=args.snr)
    store = open_store(args.db) if args.save else None
    rate = args.rate or s.tts_sample_rate
    asyncio.run(chat(url=args.url, voice=voice, noise=noise, sample_rate=rate,
                     user_id=args.user_id, store=store,
                     ready_timeout=args.ready_timeout,
                     turn_timeout=args.turn_timeout))
    return 0


def _cmd_voice_synth(args: argparse.Namespace) -> int:
    from .config import get_settings
    from .audio import NoiseConfig
    from .tts import VoiceProfile, render

    s = get_settings()
    voice = VoiceProfile(language_code=args.language or s.tts_language,
                         name=args.voice or s.tts_voice,
                         speaking_rate=args.speaking_rate, pitch=args.pitch)
    noise = NoiseConfig(kind=args.noise, snr_db=args.snr)
    buf = render(args.text, voice=voice, sample_rate=args.rate, noise=noise)
    buf.save_pcm(args.out)
    print(f"wrote {args.out}  ({len(buf.to_pcm16())} bytes, "
          f"{buf.duration_ms:.0f} ms, {buf.sample_rate} Hz raw PCM16)")
    if args.wav:
        wav_path = args.out.rsplit(".", 1)[0] + ".wav"
        buf.save_wav(wav_path)
        print(f"wrote {wav_path}")
    return 0


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(prog="agentmark",
                                     description="Voice/chat AI agent testing SDK")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run scenarios from a Python file")
    run.add_argument("path", help="path to a .py file defining Scenario objects")
    run.add_argument("--junit", metavar="PATH", help="write a JUnit XML report")
    run.add_argument("-v", "--verbose", action="store_true",
                     help="show passing checks and transcripts too")
    run.add_argument("--no-color", action="store_true", help="disable ANSI color")
    run.set_defaults(func=_cmd_run)

    gen = sub.add_parser("gen", help="auto-generate a scenario suite (Phase 4)")
    gen.add_argument("spec", help=".py exposing `agent_spec`, or a .json AgentSpec")
    gen.add_argument("-n", "--count", type=int, default=10)
    gen.add_argument("-o", "--out", default=None, help="write scenarios as JSON")
    gen.add_argument("--coverage", action="store_true", help="print tool coverage")
    gen.set_defaults(func=_cmd_gen)

    sweep = sub.add_parser("sweep",
                           help="run a suite concurrently at scale (Phase 5)")
    sweep.add_argument("path", help="path to a .py file defining Scenario objects")
    sweep.add_argument("--runs", type=int, default=None,
                       help="override each scenario's run count (pass-rate over N)")
    sweep.add_argument("--workers", type=int, default=None,
                       help="max concurrent workers (default: min(32, cpu*5))")
    sweep.add_argument("--retries", type=int, default=1,
                       help="retries per scenario on transient error")
    sweep.add_argument("--suite", default=None, help="storage label (default: filename)")
    sweep.add_argument("--db", default=None, help="run-history DB (default as `serve`)")
    sweep.add_argument("--resume", action="store_true",
                       help="skip scenarios already stored under this suite label")
    sweep.add_argument("--no-store", action="store_true", help="don't persist")
    sweep.set_defaults(func=_cmd_sweep)

    ing = sub.add_parser("ingest",
                         help="ingest a recorded live call (Phase 6) into history")
    ing.add_argument("path", help="JSON call log (role-tagged turns or /live_stream)")
    ing.add_argument("--id", default=None, help="scenario id (default: file stem)")
    ing.add_argument("--suite", default="live", help="suite/label to file it under")
    ing.add_argument("--db", default=None, help="run-history DB (default as `serve`)")
    ing.add_argument("--no-store", action="store_true",
                     help="normalize + evaluate only, don't persist")
    ing.set_defaults(func=_cmd_ingest)

    srv = sub.add_parser("serve", help="launch the web dashboard (run/report suites)")
    srv.add_argument("--host", default="0.0.0.0",
                     help="bind address (0.0.0.0 to reach it over the LAN)")
    srv.add_argument("--port", type=int, default=8781)
    srv.add_argument("--suites", default="examples",
                     help="directory of scenario suites to expose")
    srv.add_argument("--db", default=None,
                     help="SQLite run-history DB path "
                          "(default: $AGENTMARK_DB or ~/.agentmark/runs.db)")
    srv.set_defaults(func=_cmd_serve)

    voice = sub.add_parser("voice", help="voice simulation (Phase 3)")
    vsub = voice.add_subparsers(dest="voice_command", required=True)
    serve = vsub.add_parser("serve", help="launch the Voice Studio web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8770)
    serve.set_defaults(func=_cmd_voice_serve)
    chat = vsub.add_parser("chat",
                           help="type → speech → live agent; print transcript, "
                                "tool calls & voice metrics (reality loop)")
    chat.add_argument("--url", default="ws://localhost:2005/live_stream",
                      help="the agent's /live_stream WebSocket URL")
    chat.add_argument("--voice", default=None, help="Cloud TTS voice (accent), "
                      "e.g. en-IN-Neural2-A / hi-IN-Neural2-B")
    chat.add_argument("--language", default=None, help="TTS language code")
    chat.add_argument("--speaking-rate", type=float, default=1.0)
    chat.add_argument("--pitch", type=float, default=0.0)
    chat.add_argument("--noise", default="none",
                      choices=["none", "white", "telephony"],
                      help="realism: inject noise or 8 kHz telephony band")
    chat.add_argument("--snr", type=float, default=20.0, help="signal-to-noise dB")
    chat.add_argument("--rate", type=int, default=None,
                      help="sample rate (Hz); 8000 mimics a phone call")
    chat.add_argument("--user-id", default="agentmark_tester")
    chat.add_argument("--ready-timeout", type=float, default=15.0)
    chat.add_argument("--turn-timeout", type=float, default=35.0)
    chat.add_argument("--save", action="store_true",
                      help="persist the conversation to run history (dashboard)")
    chat.add_argument("--db", default=None, help="run-history DB path")
    chat.set_defaults(func=_cmd_voice_chat)

    synth = vsub.add_parser("synth", help="synthesize one utterance to a .pcm file")
    synth.add_argument("text")
    synth.add_argument("-o", "--out", default="utterance.pcm")
    synth.add_argument("--voice", default=None)
    synth.add_argument("--language", default=None)
    synth.add_argument("--rate", type=int, default=None, help="sample rate (Hz)")
    synth.add_argument("--speaking-rate", type=float, default=1.0)
    synth.add_argument("--pitch", type=float, default=0.0)
    synth.add_argument("--noise", default="none", choices=["none", "white", "telephony"])
    synth.add_argument("--snr", type=float, default=20.0)
    synth.add_argument("--wav", action="store_true", help="also write a .wav alongside")
    synth.set_defaults(func=_cmd_voice_synth)

    sub.add_parser("version", help="print version").set_defaults(
        func=lambda a: (print(_version()), 0)[1])

    args = parser.parse_args(argv)
    return args.func(args)


def _version() -> str:
    from . import __version__
    return f"agentmark {__version__}"


if __name__ == "__main__":
    raise SystemExit(main())
