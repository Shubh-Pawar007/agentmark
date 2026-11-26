"""Reporting — console output and JUnit XML (a Phase 7 preview).

JUnit + exit codes are what make Agentmark a CI gate: any test runner or CI
system already knows how to consume them.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from .runner import ScenarioReport

_GREEN = "\033[32m"
_RED = "\033[31m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def print_report(reports: list[ScenarioReport], verbose: bool = False,
                 color: bool = True) -> None:
    def c(code: str, s: str) -> str:
        return f"{code}{s}{_RESET}" if color else s

    total = len(reports)
    failed = sum(1 for r in reports if not r.passed)
    for rep in reports:
        tag = c(_GREEN, "PASS") if rep.passed else c(_RED, "FAIL")
        rate = f" ({rep.pass_rate:.0%} of {len(rep.runs)} runs)" if len(rep.runs) > 1 else ""
        print(f"{tag}  {rep.scenario_id}{rate}")

        if rep.passed and not verbose:
            continue

        # Show the first failing run's detail (or the first run if verbose).
        run = next((r for r in rep.runs if not r.passed), rep.runs[0])
        if run.error:
            print(c(_RED, f"      error: {run.error}"))
        for a in run.assertions:
            if a.passed and not verbose:
                continue
            mark = c(_GREEN, "✓") if a.passed else c(_RED, "✗")
            detail = f"  {c(_DIM, a.detail)}" if a.detail else ""
            print(f"      {mark} {a.name}{detail}")
        if run.judge and (verbose or not run.judge.passed):
            jm = c(_GREEN, "✓") if run.judge.passed else c(_RED, "✗")
            print(f"      {jm} judge score={run.judge.score:.2f} — {run.judge.reasoning}")
        if verbose or not run.passed:
            print(c(_DIM, _indent(run.trace.transcript(), 6)))

    print()
    summary = f"{total - failed}/{total} scenarios passed"
    print(c(_GREEN if failed == 0 else _RED, summary))


def to_junit(reports: list[ScenarioReport]) -> str:
    failures = sum(1 for r in reports if not r.passed)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>']
    lines.append(f'<testsuite name="agentmark" tests="{len(reports)}" '
                 f'failures="{failures}">')
    for rep in reports:
        lines.append(f'  <testcase classname="agentmark" '
                     f'name="{escape(rep.scenario_id)}">')
        if not rep.passed:
            run = next((r for r in rep.runs if not r.passed), rep.runs[0])
            msg = run.error or "; ".join(
                f"{a.name}: {a.detail}" for a in run.assertions if not a.passed)
            if run.judge and not run.judge.passed:
                msg += f"; judge: {run.judge.reasoning}"
            lines.append(f'    <failure message="{escape(msg[:200])}">'
                         f'{escape(run.trace.transcript())}</failure>')
        lines.append('  </testcase>')
    lines.append('</testsuite>')
    return "\n".join(lines)


def _indent(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + line for line in text.splitlines())
