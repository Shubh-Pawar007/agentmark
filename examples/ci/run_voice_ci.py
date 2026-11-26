"""CI entrypoint — run the voice suite, emit JUnit, set the exit code.

    python examples/ci/run_voice_ci.py                 # local iteration
    AGENT_WS_URL=wss://staging/live_stream \
        python examples/ci/run_voice_ci.py             # against staging

Exit code is 0 only if every scenario meets MIN_PASS_RATE; non-zero fails the
CI job. Writes JUnit XML to $JUNIT_OUT (default: voice-results.xml) for the
pipeline to publish.
"""
from __future__ import annotations

import asyncio
import os
import sys

# Make `examples.ci.voice_suite` importable when run from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentmark.report import print_report, to_junit          # noqa: E402
from agentmark.voice_agent import evaluate_voice              # noqa: E402
from examples.ci.voice_suite import SUITE, MIN_PASS_RATE     # noqa: E402

JUNIT_OUT = os.environ.get("JUNIT_OUT", "voice-results.xml")


async def main() -> int:
    print(f"Running {len(SUITE)} voice scenario(s); gate = {MIN_PASS_RATE:.0%} pass-rate\n")

    # Sequential: each run holds its own live WebSocket session.
    reports = [await evaluate_voice(s) for s in SUITE]

    print_report(reports, verbose=True, color=sys.stdout.isatty())

    with open(JUNIT_OUT, "w") as f:
        f.write(to_junit(reports))
    print(f"\nJUnit written to {JUNIT_OUT}")

    below = [r for r in reports if r.pass_rate < MIN_PASS_RATE]
    if below:
        print("\nBELOW GATE:")
        for r in below:
            print(f"  {r.id}: {r.pass_rate:.0%} < {MIN_PASS_RATE:.0%}")
        return 1
    print("\nAll scenarios met the pass-rate gate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
