"""
File and media builders: PowerPoint, mind map drawing and the reel video.

This is not part of the RAG logic (that lives in rag.py). It only turns the LLM's
structured output into files:

    build_pptx(deck)    slides      -> .pptx file          (python-pptx)
    mindmap_html(mm)    mind map    -> interactive drawing (vis-network, runs in the browser)
    build_reel(reel)    video script -> .mp4 with voice    (Pillow + gTTS + ffmpeg)

Easy things to customise:
    PALETTE      colours of the mind map and slides
    GRADIENTS    background colours of the reel
    lang="en"    voice language, in _tts()
    "Study Mate" brand name shown on the reel, in _scene_image()
"""
import io
import json
import os
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PALETTE = ["#6C5CE7", "#00B894", "#E17055", "#0984E3", "#E84393", "#FDCB6E", "#00CEC9", "#D63031"]


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mix_with_white(h, amount=0.82):
    r, g, b = _hex_to_rgb(h)
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * amount) for c in (r, g, b))


# =====================================================
# 1. PowerPoint
# =====================================================
def build_pptx(deck):
    """deck.title, deck.slides[i].title / .bullets / .notes  ->  .pptx bytes"""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    def rgb(h):
        return RGBColor(*_hex_to_rgb(h))

    def rect(slide, x, y, w, h, color):
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(color)
        shape.line.fill.background()
        return shape

    def text(slide, content, x, y, w, h, size, color="#1F1B3A", bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = content
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
        return box

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Title slide
    s = prs.slides.add_slide(blank)
    rect(s, 0, 0, 13.333, 7.5, "#6C5CE7")
    rect(s, 0, 5.4, 13.333, 2.1, "#4B3FC0")
    text(s, deck.title, 0.9, 2.2, 11.5, 2.2, 44, "#FFFFFF", True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "Made with Study Mate Pro", 0.9, 6.2, 11.5, 0.6, 18, "#E5E1FF")

    # Content slides
    for i, sl in enumerate(deck.slides, start=1):
        accent = PALETTE[(i - 1) % len(PALETTE)]
        s = prs.slides.add_slide(blank)
        rect(s, 0, 0, 13.333, 7.5, "#FFFFFF")
        rect(s, 0, 0, 0.35, 7.5, accent)
        rect(s, 0.9, 1.55, 1.4, 0.07, accent)
        text(s, sl.title, 0.9, 0.5, 11.5, 1.0, 34, "#1F1B3A", True, anchor=MSO_ANCHOR.MIDDLE)

        box = s.shapes.add_textbox(Inches(0.9), Inches(1.95), Inches(11.5), Inches(4.8))
        tf = box.text_frame
        tf.word_wrap = True
        for j, bullet in enumerate(sl.bullets[:6]):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.space_after = Pt(14)
            run = p.add_run()
            run.text = "\u2022  " + bullet
            run.font.size = Pt(24)
            run.font.color.rgb = rgb("#2D2A4A")
        text(s, f"{i}", 12.3, 6.8, 0.7, 0.5, 14, accent, True, PP_ALIGN.RIGHT)
        if getattr(sl, "notes", ""):
            s.notes_slide.notes_text_frame.text = sl.notes

    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


# =====================================================
# 2. Interactive mind map (vis-network inside an iframe)
# =====================================================
def mindmap_html(mm, height=620):
    """mm.center, mm.branches[i].name / .children  ->  HTML string for components.html"""
    nodes, edges = [], []
    nodes.append({
        "id": 0, "label": textwrap.fill(mm.center, 18), "shape": "box", "margin": 16,
        "color": {"background": "#4B3FC0", "border": "#2D2480"},
        "font": {"color": "#FFFFFF", "size": 24, "face": "Segoe UI, Arial"},
    })
    nid = 1
    for bi, branch in enumerate(mm.branches):
        col = PALETTE[bi % len(PALETTE)]
        bid = nid
        nid += 1
        nodes.append({
            "id": bid, "label": textwrap.fill(branch.name, 18), "shape": "box", "margin": 12,
            "color": {"background": col, "border": col},
            "font": {"color": "#FFFFFF", "size": 18, "face": "Segoe UI, Arial"},
        })
        edges.append({"from": 0, "to": bid, "color": {"color": col}, "width": 4})
        for child in branch.children:
            cid = nid
            nid += 1
            nodes.append({
                "id": cid, "label": textwrap.fill(child, 24), "shape": "box", "margin": 9,
                "color": {"background": _mix_with_white(col), "border": col},
                "font": {"color": "#1F1B3A", "size": 14, "face": "Segoe UI, Arial"},
            })
            edges.append({"from": bid, "to": cid, "color": {"color": col}, "width": 2})

    data = json.dumps({"nodes": nodes, "edges": edges}).replace("</", "<\\/")
    return f"""
<div style="font-family:Segoe UI,Arial,sans-serif;color:#6b6890;font-size:13px;margin-bottom:6px">
  Drag nodes, scroll to zoom, drag the background to move around.
</div>
<div id="net" style="height:{height - 30}px;border:1px solid #e6e2ff;border-radius:16px;background:#FBFAFF"></div>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<script>
  const d = {data};
  const options = {{
    physics: {{ solver: "forceAtlas2Based",
                forceAtlas2Based: {{ gravitationalConstant: -90, springLength: 130, springConstant: 0.06 }},
                stabilization: {{ iterations: 250 }} }},
    edges: {{ smooth: {{ type: "continuous" }} }},
    interaction: {{ hover: true, zoomView: true, dragNodes: true, dragView: true }}
  }};
  new vis.Network(document.getElementById("net"),
    {{ nodes: new vis.DataSet(d.nodes), edges: new vis.DataSet(d.edges) }}, options);
</script>
"""


# =====================================================
# 3. Short vertical "reel" video (slides + voice-over)
# =====================================================
W, H = 720, 1280
GRADIENTS = [
    ("#6C5CE7", "#a29bfe"), ("#00B894", "#55efc4"), ("#E17055", "#fab1a0"),
    ("#0984E3", "#74b9ff"), ("#E84393", "#fd79a8"), ("#00CEC9", "#81ecec"),
]
FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


def _font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap(draw, text, font, max_width):
    lines, current = [], ""
    for word in text.split():
        trial = (current + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _scene_image(path, heading, body, index, total, gradient):
    top, bottom = (_hex_to_rgb(c) for c in gradient)
    img = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / (H - 1)
        draw.line([(0, y), (W, y)], fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))

    # brand chip
    chip_font = _font(30)
    draw.rounded_rectangle([50, 70, 330, 130], radius=30, fill=(255, 255, 255))
    draw.text((78, 82), "Study Mate", font=chip_font, fill=top)

    # heading
    heading_font = _font(44)
    y = 300
    for line in _wrap(draw, heading.upper(), heading_font, W - 120):
        draw.text((60, y), line, font=heading_font, fill=(255, 255, 255))
        y += 58
    y += 30

    # body text: shrink until it fits
    size = 72
    while size >= 36:
        font = _font(size)
        lines = _wrap(draw, body, font, W - 120)
        if len(lines) * (size + 16) <= 560:
            break
        size -= 4
    for line in lines:
        draw.text((60, y), line, font=font, fill=(255, 255, 255))
        y += size + 16

    # progress dots
    dot_y, gap = H - 110, 36
    start_x = (W - gap * (total - 1)) // 2
    for i in range(total):
        r = 11 if i == index else 7
        x = start_x + i * gap
        draw.ellipse([x - r, dot_y - r, x + r, dot_y + r],
                     fill=(255, 255, 255) if i == index else (255, 255, 255, 120))
    img.save(path)


def _tts(text, path):
    try:
        from gtts import gTTS
        gTTS(text=text, lang="en").save(path)
        return True
    except Exception:
        return False


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("ffmpeg not found. Install imageio-ffmpeg (pip install imageio-ffmpeg).")


def _run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + result.stderr[-400:])


def build_reel(reel):
    """reel.title, reel.scenes[i].heading / .on_screen / .narration  ->  (mp4 bytes, voice_ok)"""
    scenes = [(reel.title, "Quick revision", f"Quick revision: {reel.title}")]
    scenes += [(s.heading, s.on_screen, s.narration) for s in reel.scenes]
    scenes.append(("Keep going", "Revise a little every day.", "Revise a little every day, and you will do great."))

    ffmpeg = _ffmpeg_exe()
    voice_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        segments = []
        for i, (heading, body, narration) in enumerate(scenes):
            img_path = tmp / f"s{i}.png"
            seg_path = tmp / f"seg{i}.mp4"
            _scene_image(str(img_path), heading, body, i, len(scenes), GRADIENTS[i % len(GRADIENTS)])

            audio_path = tmp / f"a{i}.mp3"
            has_voice = _tts(narration, str(audio_path))
            if has_voice:
                cmd = [ffmpeg, "-y", "-loop", "1", "-framerate", "10", "-i", str(img_path),
                       "-i", str(audio_path), "-af", "apad=pad_dur=0.6",
                       "-c:v", "libx264", "-tune", "stillimage", "-preset", "ultrafast",
                       "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2",
                       "-shortest", str(seg_path)]
            else:
                voice_ok = False
                cmd = [ffmpeg, "-y", "-loop", "1", "-framerate", "10", "-i", str(img_path),
                       "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "5",
                       "-c:v", "libx264", "-tune", "stillimage", "-preset", "ultrafast",
                       "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(seg_path)]
            _run(cmd)
            segments.append(seg_path)

        list_file = tmp / "list.txt"
        list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in segments), encoding="utf-8")
        out_path = tmp / "reel.mp4"
        _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
              "-c", "copy", str(out_path)])
        return out_path.read_bytes(), voice_ok
