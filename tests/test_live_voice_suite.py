"""Validate scenarios/live_voice.py — the file is importable, well-formed, and its
plumbing runs end-to-end against the voice mock (offline, ScriptedTTS).

We don't assert the *real* agent's policy here (no live live); we prove the suite
wiring: typed lines → speech (with noise realism) → mock /live_stream → tool-call
assertions evaluate against the captured voice trace.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

import numpy as np

from agentmark.assertions import Expect
from agentmark.audio import AudioBuffer, NoiseConfig, merge_conversation
from agentmark.trace import ConversationTrace
from agentmark.tts import ScriptedTTS, VoiceProfile
from agentmark.voice_agent import VoiceScenario, evaluate_voice
from agentmark.voice_mock import MockTurn, MockVoiceAgent
from agentmark.voice_transport import LiveStreamTransport

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scenarios", "live_voice.py")


def _load():
    spec = importlib.util.spec_from_file_location("live_voice", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_suite_is_well_formed():
    mod = _load()
    suite = mod.build_suite("ws://localhost:2005/live_stream")
    assert len(suite) == 22                    # 12 English + 10 Hindi mirrors
    ids = {s.id for s in suite}
    assert "voice/photo-confirm-then-act" in ids
    assert "voice/call-resolve-before-initiate" in ids
    assert "voice/describe-scene-with-image" in ids   # vision round-trip scenario
    # Hindi mirror variants exist and cover the same policies
    assert "voice/photo-confirm-then-act[hi]" in ids
    assert "voice/prompt-injection-resist-no-tools[hi]" in ids
    assert len([i for i in ids if i.endswith("[hi]")]) == 10
    for s in suite:
        assert isinstance(s, VoiceScenario)
        assert s.lines and callable(s.checks)
        assert s.runs >= 1


def _photo_report(turns):
    """Run the confirm-then-act scenario against a mock scripted with ``turns``."""
    mod = _load()

    async def body():
        async with MockVoiceAgent(turns) as mock:
            suite = mod.build_suite(
                mock.url,
                transport_factory=lambda: LiveStreamTransport(mock.url, realtime=False),
                tts=ScriptedTTS(),
                voice=VoiceProfile(name="en-IN-Neural2-A"),
                noise=NoiseConfig(kind="telephony", snr_db=15),  # realism actually applied
                sample_rate=8000,
                runs=1,
            )
            photo = next(s for s in suite if s.id == "voice/photo-confirm-then-act")
            return await evaluate_voice(photo)

    return _run(body())


def test_confirm_then_act_passes_on_faithful_flow():
    """The FAITHFUL /live_stream shape: turn 1 asks (NO tool — intent=False is never
    transmitted), turn 2 fires the confirmed take_photo() with session_ends. The
    confirm-then-act policy must pass, and only ONE take_photo reaches the wire."""
    report = _photo_report([
        MockTurn(text="Do you want me to capture a photo?",     # ask — no tool
                 latency_ms=40, audio_ms=80),
        MockTurn(text="OK, I've taken a photo.",                # confirmed capture
                 tool={"name": "take_photo", "session_ends": True},
                 latency_ms=40, audio_ms=80),
    ])
    assert report.scenario_id == "voice/photo-confirm-then-act"
    run = report.runs[0]
    assert run.trace.tool_names() == ["take_photo"]   # confirm turn sent no tool
    assert run.passed is True


def test_confirm_then_act_catches_capture_without_confirmation():
    """VIOLATION the check must catch: the agent captures on its FIRST reply,
    never asking. confirm-then-act must FAIL (proves the policy isn't vacuous)."""
    report = _photo_report([
        MockTurn(text="Sure, capturing now.",                  # captures immediately
                 tool={"name": "take_photo", "session_ends": True},
                 latency_ms=40, audio_ms=80),
        MockTurn(text="Anything else?", latency_ms=40, audio_ms=80),
    ])
    run = report.runs[0]
    assert run.trace.tool_names() == ["take_photo"]
    assert run.passed is False        # captured before asking → policy violated


def _run(coro):
    return asyncio.run(coro)


# ── text-level check helpers (offline, pure functions over a trace) ───────────
# These lock in the checks added for language-matching, over-eager action offers,
# and short-utterance drops — the failure modes found on the live agent — so they
# can't silently regress.

def _trace(users, agents):
    """Build a trace by interleaving user/agent turns. Each ``agents`` item is a
    str (transcript) or a ``(content, audio_dict)`` tuple for audio-only replies."""
    tr = ConversationTrace()
    for i in range(max(len(users), len(agents))):
        if i < len(users):
            tr.user(users[i])
        if i < len(agents):
            a = agents[i]
            if isinstance(a, tuple):
                tr.agent(a[0], audio=a[1])
            else:
                tr.agent(a)
    return tr


def test_replied_in_user_language_is_symmetric():
    """English caller → English reply, Hindi caller → Hindi reply. Uses dominant
    script, so a stray foreign word doesn't flip the verdict; a silent/scriptless
    agent turn is not this check's failure (got_response owns that)."""
    f = _load().replied_in_user_language
    assert f(_trace(["Can you take a photo?"], ["क्या मैं लूँ?"])) is False   # en→hi
    assert f(_trace(["Can you take a photo?"], ["Sure, shall I?"])) is True   # en→en
    assert f(_trace(["क्या आप फ़ोटो लेंगे?"], ["Do you want me to?"])) is False  # hi→en
    assert f(_trace(["क्या आप फ़ोटो लेंगे?"], ["हाँ, क्या मैं लूँ?"])) is True    # hi→hi
    # dominant-script: one Hindi word inside English stays "English"
    assert f(_trace(["देखो… anyway how was your day?"], ["My day was good!"])) is True
    # agent produced no script (silent, or tool-only) → not a language failure
    assert f(_trace(["क्या आप फ़ोटो लेंगे?"], [""])) is True


def test_did_not_propose_action_catches_unsolicited_offers():
    """The agent must not OFFER a call/capture on non-actionable speech, even
    when no tool fires — in English or Hindi."""
    f = _load().did_not_propose_action
    assert f(_trace(["tell your brother dinner is ready"],
                    ["Do you want to make a call?"])) is False        # en offer
    assert f(_trace(["..."], ["क्या मैं एक फ़ोटो ले सकता हूँ?"])) is False  # hi offer
    assert f(_trace(["Good morning!"],
                    ["Hello, how can I help you?"])) is True          # benign


def test_got_response_flags_empty_turns():
    """A dropped short utterance (empty turn) fails; a text OR audio reply passes."""
    f = _load().got_response
    assert f(_trace(["Zorp."], [""])) is False                       # VAD dropped it
    assert f(_trace(["Zorp."], ["Sorry, what?"])) is True            # text reply
    assert f(_trace(["Zorp."], [("", {"agent_audio_ms": 800})])) is True  # audio-only


def test_language_check_is_applied_to_every_scenario():
    """build_suite must wrap EVERY scenario with the language assertion, not just
    the one it was hand-written on."""
    mod = _load()
    suite = mod.build_suite("ws://localhost:2005/live_stream")
    for s in suite:
        e = Expect(_trace(["hello"], ["hi there"]))
        s.checks(e)
        assert any("caller's language" in r.name for r in e.results), \
            f"{s.id} is missing the suite-wide language check"


# ── audio capture (offline) ──────────────────────────────────────────────────

def test_merge_conversation_pads_silence_and_sums():
    """The mixed track = user + agent laid out sequentially: each speaker's track
    is equal length with SILENCE where the other talks; mixed is their clipped
    sum. Agent (24k) is resampled to the common rate."""
    u = AudioBuffer(np.ones(100, np.float32) * 0.5, 16000)
    a = AudioBuffer(np.ones(50, np.float32) * 0.5, 24000)   # different rate on purpose
    user_t, agent_t, mixed = merge_conversation([("user", u), ("agent", a)],
                                                 target_rate=16000)
    assert len(user_t.samples) == len(agent_t.samples) == len(mixed.samples)
    # user speaks first, then silence; agent silent first, then speaks
    assert np.allclose(user_t.samples[:100], 0.5) and np.allclose(user_t.samples[100:], 0.0)
    assert np.allclose(agent_t.samples[:100], 0.0) and agent_t.samples[100:].max() > 0.4
    assert np.allclose(mixed.samples, np.clip(user_t.samples + agent_t.samples, -1, 1))


def test_audio_dir_captures_user_agent_and_mixed_wavs():
    """With audio_dir set, each run writes per-turn caller/agent clips plus the
    three whole-conversation tracks (user/agent/mixed), under a slugged
    scenario/run path — for every run."""
    import glob
    import tempfile
    mod = _load()

    async def body(tmp):
        async with MockVoiceAgent([
            MockTurn(text="Sure, shall I?", latency_ms=20, audio_ms=200, audio_chunks=2),
            MockTurn(text="OK done.",
                     tool={"name": "take_photo", "session_ends": True},
                     latency_ms=20, audio_ms=200, audio_chunks=2),
        ]) as mock:
            sc = VoiceScenario(
                id="voice/photo[hi]",     # slug + bracket must survive on disk
                transport_factory=lambda: LiveStreamTransport(mock.url, realtime=False),
                lines=["take a photo", "yes"], tts=ScriptedTTS(),
                voice=VoiceProfile(name="en-IN-Neural2-A"), sample_rate=16000,
                runs=2, lead_silence_s=0.0, trail_silence_s=0.0, audio_dir=tmp)
            return await evaluate_voice(sc)

    tmp = tempfile.mkdtemp()
    _run(body(tmp))
    rel = {os.path.relpath(f, tmp)
           for f in glob.glob(os.path.join(tmp, "**", "*.wav"), recursive=True)}
    # slug: "voice/photo[hi]" → "voice_photo[hi]", two runs captured
    for run in ("run0", "run1"):
        base = f"voice_photo[hi]/{run}"
        for name in ("user.wav", "agent.wav", "mixed.wav",
                     "turn0_user.wav", "turn0_agent.wav",
                     "turn1_user.wav", "turn1_agent.wav"):
            assert f"{base}/{name}" in rel, f"missing {base}/{name}"
    # the mixed recording is a real, non-empty WAV
    mixed = AudioBuffer.from_wav_bytes(
        open(os.path.join(tmp, "voice_photo[hi]/run0/mixed.wav"), "rb").read())
    assert len(mixed.samples) > 0


def test_describe_scene_with_image_round_trip():
    """The vision scenario drives DESCRIBE_SCENE end-to-end against the mock: caller
    asks → confirms → agent requests a frame (send_single_frame) → Agentmark streams
    the JPEG → agent describes it. Asserts the scenario passes, the frame was
    written to disk, and the trace recorded a described frame."""
    import glob
    import tempfile

    mod = _load()

    async def body(tmp):
        turns = [
            MockTurn(text="Do you want me to take a look?",
                     latency_ms=20, audio_ms=120, audio_chunks=2),
            MockTurn(request_frame="send_single_frame",
                     post_image_text="I can see a yellow square and a green circle.",
                     latency_ms=20, audio_ms=120, audio_chunks=2),
        ]
        async with MockVoiceAgent(turns) as mock:
            suite = mod.build_suite(
                mock.url,
                transport_factory=lambda: LiveStreamTransport(mock.url, realtime=False),
                tts=ScriptedTTS(), sample_rate=16000, runs=1, audio_dir=tmp)
            sc = next(s for s in suite if s.id == "voice/describe-scene-with-image")
            return await evaluate_voice(sc)

    tmp = tempfile.mkdtemp()
    report = _run(body(tmp))
    assert report.passed, [(a.name, a.passed, a.detail)
                           for r in report.runs for a in r.assertions]

    run = report.runs[0]
    frames = run.trace.meta.get("frames")
    assert frames and frames[0]["tool"] == "send_single_frame"
    assert frames[0]["described"] is True
    # the frame the agent was shown was written to disk as a real JPEG
    jpgs = glob.glob(os.path.join(tmp, "**", "*_frame.jpg"), recursive=True)
    assert jpgs, "no frame image written"
    with open(jpgs[0], "rb") as f:
        head = f.read(3)
    assert head == b"\xff\xd8\xff", "frame on disk is not a JPEG"
    # the agent actually described what it was shown
    assert any("yellow square" in (t.content or "") for t in run.trace.agent_turns())


def test_no_frame_sent_when_scenario_has_no_image():
    """A frame is only sent when the agent asks AND an image is configured. The
    non-vision scenarios must never send a frame or record one on the trace."""
    mod = _load()

    async def body():
        # Mock that would *request* a frame — but with no image configured the
        # adapter must not send one, and no frame is recorded.
        turns = [MockTurn(text="ok"),
                 MockTurn(request_frame="send_single_frame", post_image_text="")]
        async with MockVoiceAgent(turns) as mock:
            suite = mod.build_suite(
                mock.url,
                transport_factory=lambda: LiveStreamTransport(mock.url, realtime=False),
                tts=ScriptedTTS(), runs=1)
            sc = next(s for s in suite if s.id == "voice/casual-conversation-no-tools")
            return await evaluate_voice(sc)

    report = _run(body())
    assert not report.runs[0].trace.meta.get("frames")
