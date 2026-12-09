"""Render docs/assets/privoid-demo.gif from a real capture (scripts/demo/out/capture.json).

    uv run --with pillow python scripts/demo/render_gif.py

Every string shown comes from the capture: the prompt the app sent, the prompt the model
received (via capture_proxy.py), the model's raw streamed tokens, what the app received, the
X-Privoid-* headers and the blocked attack. The stream is replayed slower than real time so it is
readable; the real duration is printed in the frame.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privoid_gateway.pipeline.redact import StreamRestorer  # noqa: E402  (the gateway's own code)

CAPTURE = HERE / "out" / "capture.json"
OUT_GIF = ROOT / "docs" / "assets" / "privoid-demo.gif"

W, H = 1000, 720
PAD = 24
BG = (13, 17, 23)
PANEL = (22, 27, 34)
BORDER = (48, 54, 61)
FG = (230, 237, 243)
MUTED = (139, 148, 158)
ACCENT = (163, 113, 247)
PII_FG, PII_BG = (255, 196, 120), (74, 45, 12)
PH_FG, PH_BG = (126, 231, 135), (18, 61, 31)
CHUNK_BGS = ((33, 40, 50), (44, 54, 68))
RED_FG, RED_BG = (255, 129, 130), (73, 20, 24)
OK = (63, 185, 80)


def _font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    for name in names:
        for base in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
            if (base / name).exists():
                return ImageFont.truetype(str(base / name), size)
    return ImageFont.load_default(size)


MONO = _font(["consola.ttf", "DejaVuSansMono.ttf"], 17)
MONO_B = _font(["consolab.ttf", "DejaVuSansMono-Bold.ttf"], 17)
TITLE = _font(["segoeuib.ttf", "DejaVuSans-Bold.ttf"], 22)
LABEL = _font(["segoeuib.ttf", "DejaVuSans-Bold.ttf"], 15)
SMALL = _font(["segoeui.ttf", "DejaVuSans.ttf"], 14)
CW = MONO.getlength("M")
LH = 25

Seg = tuple[str, tuple, tuple | None]  # text, fg, bg


# ---------------------------------------------------------------------------
# Data from the capture
# ---------------------------------------------------------------------------


def derive_mapping(original: str, redacted: str) -> dict[str, str]:
    """Recover placeholder -> value by aligning the app's prompt with what the model received."""
    parts = re.split(r"(\[[A-Z][A-Z0-9_]*_\d+\])", redacted)
    pattern = "".join("(.+?)" if i % 2 else re.escape(p) for i, p in enumerate(parts))
    m = re.fullmatch(pattern, original, re.DOTALL)
    if not m:
        sys.exit("could not align original and redacted prompt")
    return dict(zip(parts[1::2], m.groups(), strict=True))


def styled(text: str, needles: dict[str, tuple[tuple, tuple]]) -> list[Seg]:
    if not needles:
        return [(text, FG, None)]
    rx = re.compile("|".join(re.escape(n) for n in sorted(needles, key=len, reverse=True)))
    out: list[Seg] = []
    pos = 0
    for m in rx.finditer(text):
        if m.start() > pos:
            out.append((text[pos : m.start()], FG, None))
        fg, bg = needles[m.group(0)]
        out.append((m.group(0), fg, bg))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], FG, None))
    return out


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def layout(segs: list[Seg], cols: int) -> list[list[Seg]]:
    """Word-wrap styled segments into lines of at most `cols` characters."""
    lines: list[list[Seg]] = [[]]
    col = 0
    for text, fg, bg in segs:
        for piece in re.findall(r"\S+|\s+", text):
            if not piece.isspace() and col + len(piece) > cols and col > 0:
                lines.append([])
                col = 0
            if piece.isspace() and col == 0 and lines[-1] == [] and len(lines) > 1:
                continue
            lines[-1].append((piece, fg, bg))
            col += len(piece)
    return lines


def draw_segs(d: ImageDraw.ImageDraw, x: int, y: int, segs: list[Seg], cols: int) -> int:
    for line in layout(segs, cols):
        merged: list[list] = []
        for text, fg, bg in line:  # one highlight box per run of same style (no seams at spaces)
            if merged and merged[-1][1] == fg and merged[-1][2] == bg and bg not in CHUNK_BGS:
                merged[-1][0] += text
            else:
                merged.append([text, fg, bg])
        cx = x
        for text, fg, bg in merged:
            w = CW * len(text)
            if bg is not None:
                d.rounded_rectangle((cx - 1, y - 2, cx + w + 1, y + LH - 6), radius=4, fill=bg)
            d.text((cx, y), text, font=MONO_B if bg in (PII_BG, PH_BG) else MONO, fill=fg)
            cx += w
        y += LH
    return y


def panel(d: ImageDraw.ImageDraw, y: int, h: int, label: str, note: str = "") -> int:
    d.rounded_rectangle((PAD, y, W - PAD, y + h), radius=10, fill=PANEL, outline=BORDER)
    d.text((PAD + 16, y + 10), label, font=LABEL, fill=ACCENT)
    if note:
        d.text(
            (W - PAD - 16 - d.textlength(note, font=SMALL), y + 12), note, font=SMALL, fill=MUTED
        )
    return y + 38


def header(d: ImageDraw.ImageDraw, subtitle: str) -> None:
    d.text((PAD, 18), "privoid-gateway", font=TITLE, fill=FG)
    d.text(
        (PAD + d.textlength("privoid-gateway  ", font=TITLE), 24), subtitle, font=SMALL, fill=MUTED
    )


def footer(d: ImageDraw.ImageDraw, text: str, color=MUTED) -> None:
    d.text((PAD, H - 34), text, font=SMALL, fill=color)


COLS = int((W - 2 * PAD - 32) / CW)


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


def main() -> None:
    cap = json.loads(CAPTURE.read_text(encoding="utf-8"))
    s, attack = cap["stream"], cap["attack"]
    prompt, received = s["prompt"], s["model_received"]
    mapping = derive_mapping(prompt, received)
    hdr = s["headers"]
    up = s["upstream_chunks"]
    real_ms = (up[-1]["t"] - up[0]["t"]) * 1000 if up else 0.0

    # Replay the model's real token stream through the gateway's own StreamRestorer and
    # check it reproduces exactly what the app received in the recorded run.
    restorer = StreamRestorer(mapping)
    steps: list[tuple[int, str, str]] = []  # (#chunks shown, restored so far, held buffer)
    restored = ""
    for i, ch in enumerate(up, 1):
        restored += restorer.feed(ch["text"])
        steps.append((i, restored, restorer.pending_buffer))
    restored += restorer.flush()
    app_text = "".join(c["text"] for c in s["client_chunks"])
    if restored != app_text:
        sys.exit("replayed restore does not match the recorded app output")
    steps.append((len(up), restored, ""))

    # Which raw chunks carry part of a placeholder (by character position in the raw stream).
    raw = "".join(c["text"] for c in up)
    spans = [m.span() for m in re.finditer(r"\[[A-Z][A-Z0-9_]*_\d+\]", raw)]
    ph_chunks: set[int] = set()
    pos = 0
    for i, ch in enumerate(up):
        a, b = pos, pos + len(ch["text"])
        if any(a < e and sp < b and ch["text"].strip() for sp, e in spans):
            ph_chunks.add(i)
        pos = b

    pii_style = {v: (PII_FG, PII_BG) for v in mapping.values()}
    ph_style = {k: (PH_FG, PH_BG) for k in mapping}
    timings = dict(
        kv.split("=") for kv in hdr.get("x-privoid-stage-timings-ms", "").split(",") if "=" in kv
    )
    sub = f"real run · RTX 3060 · {cap['recorded_at'][:10]}"

    frames: list[tuple[Image.Image, int]] = []

    def frame(
        ms: int,
        prompt_n: int,
        show_recv: bool,
        n_chunks: int,
        restored_txt: str,
        held: str,
        done: bool,
    ) -> None:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d, sub)
        y = 60
        y = panel(d, y, 100, "1  Your app sends", "OpenAI SDK · base_url=http://localhost:8000/v1")
        shown = prompt[:prompt_n]
        draw_segs(d, PAD + 16, y, styled(shown, pii_style if prompt_n >= len(prompt) else {}), COLS)
        y = 60 + 100 + 12
        note = ""
        if show_recv:
            note = (
                f"guard {float(timings.get('guard', 0)):.0f} ms passed  ·  redact "
                f"{float(timings.get('redact', 0)):.0f} ms  ·  "
                f"{hdr.get('x-privoid-pii-redacted')} PII replaced"
            )
        y2 = panel(d, y, 100, "2  The model receives", note)
        if show_recv:
            draw_segs(d, PAD + 16, y2, styled(received, ph_style), COLS)
        y = y + 100 + 12
        y3 = panel(
            d,
            y,
            126,
            "3  Model streams back (raw tokens)",
            f"{len(up)} tokens in {real_ms:,.0f} ms real time, replayed slowly" if n_chunks else "",
        )
        segs: list[Seg] = []
        for i, ch in enumerate(up[:n_chunks]):
            fg = PH_FG if i in ph_chunks else FG
            segs.append((ch["text"], fg, CHUNK_BGS[i % 2]))
        draw_segs(d, PAD + 16, y3, segs, COLS)
        y = y + 126 + 12
        hold_note = f'holding "{held}" until the placeholder closes' if held else ""
        y4 = panel(d, y, 126, "4  Your app receives", hold_note)
        draw_segs(d, PAD + 16, y4, styled(restored_txt, pii_style), COLS)
        y = y + 126 + 12
        if done:
            d.rounded_rectangle((PAD, y, W - PAD, y + 92), radius=10, fill=PANEL, outline=BORDER)
            lines = [
                f"x-privoid-route: {hdr.get('x-privoid-route')}   "
                f"x-privoid-router-mode: {hdr.get('x-privoid-router-mode')}",
                f"x-privoid-pii-redacted: {hdr.get('x-privoid-pii-redacted')}   "
                f"x-privoid-latency-ms: {hdr.get('x-privoid-latency-ms')}   "
                f"x-privoid-cost-saved-usd: {hdr.get('x-privoid-cost-saved-usd')}",
            ]
            for i, ln in enumerate(lines):
                d.text((PAD + 16, y + 16 + i * LH), ln, font=MONO, fill=MUTED)
            d.text(
                (PAD + 16, y + 16 + 2 * LH),
                "The model never saw a name, email or card number.",
                font=MONO_B,
                fill=OK,
            )
        footer(
            d, "github.com/Siyamfahad/privoid-gateway  ·  Apache-2.0  ·  self-hosted, one 12 GB GPU"
        )
        frames.append((img, ms))

    # 1. type the prompt
    step = max(1, len(prompt) // 45)
    for n in range(0, len(prompt), step):
        frame(40, n, False, 0, "", "", False)
    frame(1000, len(prompt), False, 0, "", "", False)
    # 2. redacted prompt appears
    frame(1700, len(prompt), True, 0, "", "", False)
    # 3/4. stream replay
    for n, rest, held in steps[:-1]:
        frame(230 if held else 90, len(prompt), True, n, rest, held, False)
    frame(3800, len(prompt), True, len(up), restored, "", True)

    # 5. attack scene
    def attack_frame(ms: int, n: int, blocked: bool) -> None:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d, sub)
        y = panel(d, 60, 130, "1  Your app sends (or a poisoned document injects)")
        draw_segs(d, PAD + 16, y, [(attack["prompt"][:n], FG, None)], COLS)
        if blocked:
            y = 60 + 130 + 16
            d.rounded_rectangle(
                (PAD, y, W - PAD, y + 150), radius=10, fill=RED_BG, outline=(150, 40, 45)
            )
            err = attack["body"]["error"] if isinstance(attack["body"], dict) else {}
            d.text(
                (PAD + 16, y + 14),
                f"HTTP {attack['status']}  ·  {err.get('type', '')}",
                font=TITLE,
                fill=RED_FG,
            )
            draw_segs(d, PAD + 16, y + 56, [(err.get("message", ""), FG, None)], COLS)
            d.text(
                (PAD + 16, y + 112),
                "Blocked by Privoid-Guard-0.8B before any model or tool saw it.",
                font=MONO_B,
                fill=RED_FG,
            )
        footer(
            d, "github.com/Siyamfahad/privoid-gateway  ·  Apache-2.0  ·  self-hosted, one 12 GB GPU"
        )
        frames.append((img, ms))

    astep = max(1, len(attack["prompt"]) // 18)
    for n in range(0, len(attack["prompt"]), astep):
        attack_frame(40, n, False)
    attack_frame(500, len(attack["prompt"]), False)
    attack_frame(3300, len(attack["prompt"]), True)

    # Merge identical consecutive frames, then quantize and save.
    merged: list[tuple[Image.Image, int]] = []
    for img, ms in frames:
        if merged and merged[-1][0].tobytes() == img.tobytes():
            merged[-1] = (merged[-1][0], merged[-1][1] + ms)
        else:
            merged.append((img, ms))
    pal = [
        im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for im, _ in merged
    ]
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pal[1:],
        duration=[ms for _, ms in merged],
        loop=0,
        optimize=True,
        disposal=1,
    )
    total = sum(ms for _, ms in merged) / 1000
    held_frames = [im for im, ms in merged if ms == 230]
    previews = {"done": next(im for im, ms in merged if ms == 3800), "attack": merged[-1][0]}
    if held_frames:
        previews["held"] = held_frames[len(held_frames) // 2]
    for name, im in previews.items():
        im.save(HERE / "out" / f"preview_{name}.png")
    print(
        f"wrote {OUT_GIF}: {len(merged)} frames, {total:.1f} s, "
        f"{OUT_GIF.stat().st_size / 1e6:.2f} MB"
    )


if __name__ == "__main__":
    main()
