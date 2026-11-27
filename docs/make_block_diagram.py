"""Generate docs/echovlm_block_diagram.svg: the EchoVLM pipeline drawn around a real
SLAKE test study (test item 0, chest CT) and one of its test questions (item 7).

    pip install pandas pyarrow pillow
    python docs/make_block_diagram.py [docs/echovlm_block_diagram.svg]
"""

import base64
import io
import sys
import urllib.request

import pandas as pd
from PIL import Image

PARQUET = ("https://huggingface.co/datasets/mdwiratathya/SLAKE-vqa-english/"
           "resolve/main/data/test-00000-of-00001.parquet")
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/echovlm_block_diagram.svg"


def load_scan_b64(index: int = 0) -> str:
    """Downscale one SLAKE test image to 224x224 (the CLIP input size) as a small JPEG."""
    df = pd.read_parquet(io.BytesIO(urllib.request.urlopen(PARQUET).read()))
    assert df.iloc[7]["question"] == "What diseases are included in the picture?"
    img = Image.open(io.BytesIO(df.iloc[index]["image"]["bytes"])).convert("RGB")
    buf = io.BytesIO()
    img.resize((224, 224), Image.BICUBIC).save(buf, "JPEG", quality=80, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


B64 = load_scan_b64()

W, H = 1280, 880
# Official SLAKE annotation for this study (imgs/xmlab102/detection.json, 512 x 512 pixels):
# {"Lung Cancer": [x=289, y=301, w=17, h=22]}; the segmentation mask (label 245) has the same extent.
LESION = (289, 301, 17, 22)
FONT = "Helvetica, Arial, sans-serif"
C = {
    "frozen": ("#E3EEFB", "#2E6FB7"),
    "train": ("#FDEBDD", "#D2691E"),
    "data": ("#F4F4F4", "#6B6B6B"),
    "out": ("#E4F4E2", "#2E8B3A"),
}
els = []


def box(x, y, w, h, kind, rx=10, dash=False):
    f, s = C[kind]
    d = ' stroke-dasharray="6 4"' if dash else ""
    els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{s}" stroke-width="2"{d}/>')


def text(x, y, s, size=14, weight="normal", anchor="middle", color="#1F1F1F", italic=False):
    st = ' font-style="italic"' if italic else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    els.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{anchor}" fill="{color}"{st}>{s}</text>')


def lines(x, y, rows, size=13, gap=17, **kw):
    for i, r in enumerate(rows):
        text(x, y + i * gap, r, size=size, **kw)


def arrow(points, label=None, lx=None, ly=None, color="#444"):
    pts = " ".join(f"{a},{b}" for a, b in points)
    els.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2" marker-end="url(#ah)"/>')
    if label:
        text(lx, ly, label, size=12, color="#555", italic=True)


def badge(x, y, label, kind):
    f, s = C[kind]
    w = 9 * len(label) + 14
    els.append(f'<rect x="{x - w / 2}" y="{y - 13}" width="{w}" height="19" rx="9" fill="{s}"/>')
    text(x, y + 1, label, size=11, weight="bold", color="#FFFFFF")


def scan(x, y, size, grid=0):
    els.append(f'<use href="#scan" transform="translate({x},{y}) scale({size / 224:.4f})"/>')
    els.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="none" stroke="#333" stroke-width="1"/>')
    if grid:
        step = size / grid
        for i in range(1, grid):
            els.append(f'<line x1="{x + i * step:.1f}" y1="{y}" x2="{x + i * step:.1f}" y2="{y + size}" stroke="#FFB000" stroke-width="1"/>')
            els.append(f'<line x1="{x}" y1="{y + i * step:.1f}" x2="{x + size}" y2="{y + i * step:.1f}" stroke="#FFB000" stroke-width="1"/>')


# ------------------------------------------------------------------ title
text(W / 2, 34, "EchoVLM: end-to-end pipeline (193.0 M parameters, 105.5 M trainable)", size=22, weight="bold")
text(W / 2, 58, "Example: a real SLAKE test study (chest CT) and one of its test questions", size=14, color="#555")

# ------------------------------------------------------------------ row 1: vision path
Y1 = 90
box(20, Y1, 200, 250, "data")
text(120, Y1 + 24, "Input study", size=15, weight="bold")
scan(45, Y1 + 38, 150)
lines(120, Y1 + 208, ["SLAKE test set, CT chest", "native 512 × 512"], size=12, color="#444")

arrow([(222, Y1 + 113), (262, Y1 + 113)])

box(265, Y1, 200, 250, "data")
text(365, Y1 + 24, "Preprocess", size=15, weight="bold")
scan(310, Y1 + 42, 110)
lines(365, Y1 + 178, ["RGB conversion", "bicubic resize 224 × 224", "CLIP mean / std normalise", "tensor 3 × 224 × 224"], size=12, color="#444")

arrow([(467, Y1 + 113), (507, Y1 + 113)])

box(510, Y1, 250, 250, "frozen")
text(635, Y1 + 24, "CLIP ViT-B/32 encoder", size=15, weight="bold")
badge(635, Y1 + 46, "FROZEN · 87.5 M", "frozen")
scan(585, Y1 + 62, 100, grid=7)
lines(635, Y1 + 184, ["7 × 7 = 49 patches of 32 px + [CLS]", "12 layers · 12 heads · width 768", "pooled [CLS] kept; 49 patch", "tokens discarded (spatial loss)"], size=12, color="#24476E")

arrow([(762, Y1 + 113), (802, Y1 + 113)])

box(805, Y1 + 38, 175, 150, "frozen", dash=True)
text(892, Y1 + 62, "Image embedding", size=15, weight="bold")
els.append(f'<text x="892" y="{Y1 + 84}" font-family="{FONT}" font-size="15" text-anchor="middle" fill="#24476E">z ∈ ℝ<tspan dy="-6" font-size="11">768</tspan></text>')
for i in range(16):  # little vector strip
    shade = ["#9DC0E8", "#5F95D2", "#2E6FB7", "#C8DCF3"][i % 4]
    els.append(f'<rect x="{822 + i * 9}" y="{Y1 + 98}" width="8" height="22" fill="{shade}"/>')
lines(892, Y1 + 142, ["computed once per image,", "cached per split"], size=12, color="#444")

# ------------------------------------------------------------------ row 2: text path
Y2 = 380
box(20, Y2, 445, 90, "data")
text(242, Y2 + 26, "Clinical question", size=15, weight="bold")
text(242, Y2 + 56, "“What diseases are included in the picture?”", size=15, italic=True, color="#333")

arrow([(467, Y2 + 45), (507, Y2 + 45)])

box(510, Y2, 250, 90, "data")
text(635, Y2 + 26, "GPT-2 BPE tokeniser", size=15, weight="bold")
lines(635, Y2 + 50, ["“Question: …\\nAnswer:”", "vocab 50,257 · context 64"], size=12, color="#444")

arrow([(762, Y2 + 45), (802, Y2 + 45)])

box(805, Y2, 175, 90, "train")
text(892, Y2 + 26, "Token embedding", size=15, weight="bold")
lines(892, Y2 + 50, ["50,257 × 768", "38.6 M trainable"], size=12, color="#7A3B0E")

# ------------------------------------------------------------------ merge: prefix conditioning
box(1020, Y1 + 38, 240, 375, "train", dash=True)
text(1140, Y1 + 62, "Prefix conditioning", size=15, weight="bold")
lines(1140, Y1 + 84, ["z placed at position 0,", "then RMSNorm"], size=12, color="#444")
seq = [("z  (image)", "frozen"), ("Question", "data"), (":", "data"), ("What", "data"), ("diseases", "data"),
       ("…", "data"), ("?", "data"), ("\\n", "data"), ("Answer", "data"), (":", "data")]
for i, (tok, k) in enumerate(seq):
    yy = Y1 + 104 + i * 27
    f, s = C[k] if k != "data" else ("#FFFFFF", "#888")
    els.append(f'<rect x="1080" y="{yy}" width="120" height="22" rx="5" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    text(1140, yy + 16, tok, size=13, weight="bold" if tok.startswith("z") else "normal",
         color="#2E6FB7" if tok.startswith("z") else "#333")
lines(1140, Y1 + 386, ["no projection layer:", "0 extra parameters (768 = 768)"], size=12, color="#7A3B0E")

arrow([(982, Y1 + 113), (1078, Y1 + 115)])  # z -> slot 0
arrow([(982, Y2 + 45), (1018, Y2 + 45)])     # tokens -> merge

# ------------------------------------------------------------------ row 3: decoder + output
Y3 = 560

# stacked look for 4 layers
for k in (3, 2, 1):
    els.append(f'<rect x="{20 + k * 6}" y="{Y3 - k * 6}" width="700" height="190" rx="10" fill="#FBE0CB" stroke="#D2691E" stroke-width="1" opacity="0.9"/>')
box(20, Y3, 700, 190, "train")
text(370, Y3 + 26, "EchoVLM decoder: 4 pre-norm blocks (trained from scratch)", size=15, weight="bold")
badge(370, Y3 + 48, "TRAINABLE · 105.5 M", "train")
sub = [("RMSNorm", 30, 95), ("Causal self-attention", 150, 185), ("⊕", 360, 34),
       ("RMSNorm", 420, 95), ("MLP  ReLU²", 540, 120), ("⊕", 678, 34)]
for label, x, w in sub:
    yy = Y3 + 72
    els.append(f'<rect x="{x}" y="{yy}" width="{w}" height="44" rx="7" fill="#FFFFFF" stroke="#D2691E" stroke-width="1.5"/>')
    text(x + w / 2, yy + 28, label, size=13 if label != "⊕" else 20, weight="bold" if label == "⊕" else "normal")
for x1, x2 in [(125, 150), (335, 360), (394, 420), (515, 540), (660, 678)]:
    arrow([(x1, Y3 + 94), (x2 - 2, Y3 + 94)])
lines(242, Y3 + 138, ["8 heads · head dim 96 · RoPE", "QK-norm · causal mask"], size=12, color="#7A3B0E")
lines(600, Y3 + 138, ["768 → 3,072 → 768", "no bias terms"], size=12, color="#7A3B0E")
text(370, Y3 + 180, "residual: x ← x + Attn(RMSNorm(x));  x ← x + MLP(RMSNorm(x))", size=12, color="#555", italic=True)

arrow([(1140, Y1 + 415), (1140, 522), (300, 522), (300, Y3 - 22)])
arrow([(722, Y3 + 95), (762, Y3 + 95)])

box(765, Y3, 215, 190, "train")
text(872, Y3 + 26, "Output head", size=15, weight="bold")
lines(872, Y3 + 54, ["drop prefix position", "RMSNorm", "untied LM head 768 → 50,257", "(38.6 M trainable)", "tanh logit softcap = 15", "greedy decode, ≤ 12 tokens", "stop at EOS / newline"], size=12, color="#7A3B0E", gap=18)

arrow([(982, Y3 + 95), (1018, Y3 + 95)])

box(1020, Y3, 240, 245, "out")
text(1140, Y3 + 24, "Answer", size=15, weight="bold")
text(1140, Y3 + 50, "“Lung Cancer”", size=21, weight="bold", color="#1E6B2A")
IMG, IX, IY = 130, 1075, Y3 + 62
scan(IX, IY, IMG)
k = IMG / 512
lx, ly, lw, lh = (IX + LESION[0] * k, IY + LESION[1] * k, LESION[2] * k, LESION[3] * k)
cx, cy = lx + lw / 2, ly + lh / 2
els.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" fill="#FF2020" fill-opacity="0.55" stroke="#FF2020" stroke-width="1"/>')
els.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="none" stroke="#FF2020" stroke-width="2.2"/>')
els.append(f'<polyline points="{cx + 8:.1f},{cy + 8:.1f} {IX + IMG - 6},{IY + IMG - 14}" fill="none" stroke="#FF2020" stroke-width="1.6"/>')
text(IX + IMG - 4, IY + IMG - 4, "cancer", size=11, weight="bold", anchor="end", color="#FF4040")
text(1140, IY + IMG + 18, "Lung cancer: left lung (image right)", size=12, weight="bold", color="#B00000")
lines(1140, IY + IMG + 34, ["red mark = SLAKE expert annotation", "SLAKE reference answer, scored by exact match"], size=10, color="#2E5E33", gap=13)

# ------------------------------------------------------------------ legend / footer
LY = 838
for i, (k, lab) in enumerate([("frozen", "frozen (no gradients)"), ("train", "trainable"),
                               ("data", "data / preprocessing"), ("out", "output")]):
    x = 30 + i * 230
    f, s = C[k]
    els.append(f'<rect x="{x}" y="{LY - 13}" width="22" height="16" rx="3" fill="{f}" stroke="{s}" stroke-width="2"/>')
    text(x + 30, LY, lab, size=13, anchor="start")
text(1260, LY, "SLAKE test: 74.65 % exact match · CPU 0.455 s / query", size=13, anchor="end", color="#444")
text(1260, LY + 22, "Image: SLAKE dataset (Liu et al., ISBI 2021), shown for illustration", size=11, anchor="end", color="#777")

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<title>EchoVLM block diagram</title>
<defs>
<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker>
<image id="scan" width="224" height="224" href="data:image/jpeg;base64,{B64}"/>
</defs>
<rect width="{W}" height="{H}" fill="#FFFFFF"/>
{chr(10).join(els)}
</svg>
'''
open(OUT, "w").write(svg)
print(f"wrote {OUT} ({len(svg):,} bytes)")
