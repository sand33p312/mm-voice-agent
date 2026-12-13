"""Phase 2 unit tests: keyframe selector policy and scene-context routing."""
import asyncio
import io

import numpy as np
from PIL import Image, ImageDraw

from saccade.bus import Bus
from saccade.events import KeyframeSelected, SceneDescribed
from saccade.scene import SceneDescriber, SceneMemory
from saccade.vision import Keyframe, KeyframeSelector, SelectorParams, analyse_jpeg, block_diff, encode_for_vlm

RNG = np.random.default_rng(0)


def scene(objects=(), brightness=1.0, shift=(0, 0), noise=3.0, hand_x=None) -> bytes:
    img = Image.new("RGB", (640, 480), (150, 140, 130))
    d = ImageDraw.Draw(img)
    d.rectangle((40, 40, 220, 200), fill=(90, 110, 140))
    for kind, color, box in objects:
        (d.ellipse if kind == "circle" else d.rectangle)(box, fill=color)
    if hand_x is not None:
        d.ellipse((hand_x - 45, 200, hand_x + 45, 310), fill=(214, 170, 140))
    if shift != (0, 0):
        img = img.transform(img.size, Image.AFFINE, (1, 0, shift[0], 0, 1, shift[1]))
    a = np.asarray(img, np.float32) * brightness + RNG.normal(0, noise, (480, 640, 3))
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def feats(jpeg):
    return analyse_jpeg(jpeg)[0]


MUG_BLUE = ("rect", (40, 90, 200), (300, 250, 370, 340))
MUG_GREEN = ("rect", (40, 160, 70), (300, 250, 370, 340))
CARD = ("rect", (245, 245, 245), (40, 400, 120, 450))


def test_block_diff_local_change_beats_global_effects():
    base = feats(scene([MUG_BLUE]))
    swap = block_diff(feats(scene([MUG_GREEN])), base, 2)[0]
    card = block_diff(feats(scene([MUG_BLUE, CARD])), base, 2)[0]
    darker = block_diff(feats(scene([MUG_BLUE], brightness=0.75)), base, 2)[0]
    noisy = block_diff(feats(scene([MUG_BLUE], noise=10.0)), base, 2)[0]
    assert swap > 3.0 and card > 3.0                      # real local changes
    assert max(darker, noisy) < 3.0                       # global effects are not "new content"


def test_selector_ignores_camera_shake():
    sel = KeyframeSelector(SelectorParams())
    shake = [scene([MUG_BLUE], shift=(int(dx), int(dy))) for dx, dy in RNG.integers(-14, 15, (4, 2))]
    decs = run(sel, [scene([MUG_BLUE])] * 5 + shake + [scene([MUG_BLUE])] * 6)
    assert sum(d.keyframe for d in decs) == 1 and sel.stats["transients_rejected"] == 1


def run(selector, frames, t0=0.0, dt=0.2):
    out = []
    for i, jpeg in enumerate(frames):
        dec, payload = selector.push(t0 + i * dt, feats(jpeg), i)
        out.append(dec)
    return out


def test_selector_change_settles_into_one_sharp_keyframe():
    sel = KeyframeSelector(SelectorParams())
    frames = [scene([MUG_BLUE])] * 5 + [scene([MUG_BLUE], hand_x=x) for x in (600, 500, 420)] + \
             [scene([MUG_BLUE, ("circle", (210, 40, 40), (460, 280, 530, 350))])] * 6
    decs = run(sel, frames)
    keys = [d for d in decs if d.keyframe]
    assert [k.reason for k in keys] == ["initial", "settled"]
    assert sel.stats["keyframes"] == 2


def test_selector_rejects_hand_passing_through():
    sel = KeyframeSelector(SelectorParams())
    frames = [scene([MUG_BLUE])] * 5 + [scene([MUG_BLUE], hand_x=x) for x in (600, 450, 300, 150)] + \
             [scene([MUG_BLUE])] * 6
    decs = run(sel, frames)
    assert sum(d.keyframe for d in decs) == 1 and sel.stats["transients_rejected"] == 1


def test_selector_ignores_lighting_and_noise():
    sel = KeyframeSelector(SelectorParams())
    frames = [scene([MUG_BLUE])] * 5 + [scene([MUG_BLUE], brightness=b) for b in np.linspace(1, 0.7, 10)] + \
             [scene([MUG_BLUE], brightness=0.7, noise=9.0)] * 10
    assert sum(d.keyframe for d in run(sel, frames)) == 1


def test_selector_forces_keyframes_during_continuous_motion_then_restores():
    sel = KeyframeSelector(SelectorParams(max_changing_s=2.0))
    waving = [scene([MUG_BLUE], hand_x=300 + 150 * np.sin(i)) for i in range(25)]   # 5 s of waving
    decs = run(sel, [scene([MUG_BLUE])] * 5 + waving + [scene([MUG_BLUE])] * 5)
    reasons = [d.reason for d in decs if d.keyframe or d.reason == "restored"]
    assert reasons[0] == "initial" and "in_motion" in reasons and reasons[-1] == "restored"


def test_encode_for_vlm_resizes():
    jpeg, w, h = encode_for_vlm(scene([MUG_BLUE]), 320)
    assert (w, h) == (320, 240) and jpeg[:2] == b"\xff\xd8"


def _kf(i, desc=None):
    return Keyframe(id=i, t=0.0, decided_t=0.0, reason="settled", jpeg=b"\xff\xd8img", thumb_jpeg=b"",
                    width=640, height=480, sharp=1.0, d_key=5.0, description=desc, described_t=0.0 if desc else None)


def test_scene_context_routing():
    mem = SceneMemory()
    assert mem.context().reason == "no camera"
    mem.add(_kf(1, "OBJECTS: blue mug"), seq=10)
    assert mem.context().mode == "text"                         # fresh description: fast path
    mem.add(_kf(2), seq=20)
    ctx = mem.context()
    assert ctx.mode == "image" and ctx.description == "OBJECTS: blue mug" and ctx.image == b"\xff\xd8img"
    mem.selector_state, mem.latest_jpeg = "changing", b"\xff\xd8live"
    assert mem.context().image == b"\xff\xd8live"                # changing now: send what is on screen
    mem.selector_state = "stable"
    assert mem.restore(10) == 1 and mem.context().mode == "text"  # restored: description reused


def test_describer_describes_newest_and_skips_stale():
    async def go():
        bus, mem = Bus(), SceneMemory()
        d = SceneDescriber(bus, mem, None, ["mock"], min_interval_s=0.2)
        task = asyncio.create_task(d.run())
        out = bus.subscribe(SceneDescribed)
        await asyncio.sleep(0)
        for i in (1, 2, 3):                       # three keyframes in quick succession
            kf = _kf(i)
            mem.add(kf, seq=i)
            bus.publish(KeyframeSelected(keyframe=kf, frames_seen=i))
        await asyncio.sleep(0.6)
        described = [out.get_nowait().keyframe_id for _ in range(out.queue.qsize())]
        task.cancel()
        return described
    described = asyncio.run(go())
    assert described[-1] == 3 and 2 not in described          # intermediate keyframe skipped
