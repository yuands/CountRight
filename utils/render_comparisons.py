import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "dataset"
S = ROOT / "sample_pic"
OUT = ROOT / "figures"

METHODS = ["SDXL", "CountGen", "Counting Guidance", "Mitigating Count", "CountRight (Ours)"]

DIRS = ["sdxl", "CountGen", "CountingGuidance", "MitigatingCount", "CountRight"]

def row(obj, n, seed, sdxl, cg, cgd, mc, cr, base=S):
    return (obj, n, seed, [None if f is None else f"{base}/{d}/{f}" for d, f in zip(DIRS, (sdxl, cg, cgd, mc, cr))])

MAIN = [
    row("cats", 4, 571692, "cats_num=4_seed=571692.png", "4__cat__seed=571692.png", "cats_num=4_seed=571692.png", "cat_num=4_seed=571692.png", "cats_num=4_seed=571692.png"),
    row("backpacks", 5, 120599, "backpacks_num=5_seed=120599.png", "1.png", "1.png", "1.png", "1.png"),
    row("bowls", 4, 376704, "bowls_num=4_seed=376704.png", "2.png", "2.png", "2.png", "2.png"),
    row("cows", 5, 36888, "cows_num=5_seed=36888.png", "3.png", "3.png", "3.png", "3.png"),
    row("birds", 3, 506764, "birds_num=3_seed=506764.png", "3__bird__seed=506764.png", "birds_num=3_seed=506764.png", "bird_num=3_seed=506764.png", "bird_num=3_seed=506764.png"),
    row("cats", 4, 68808, "cats_num=4_seed=68808.png", "4__cat__seed=68808.png", "cats_num=4_seed=68808.png", "cat_num=4_seed=68808.png", "cat_num=4_seed=68808.png"),
    row("donuts", 4, 69685, "donuts_num=4_seed=69685.png", "4__donut__seed=69685.png", "donuts_num=4_seed=69685.png", "donut_num=4_seed=69685.png", "donut_num=4_seed=69685.png"),
    row("sheep", 7, 452168, "sheep_num=7_seed=452168.png", "7__sheep__seed=452168.png", "sheep_num=7_seed=452168.png", "sheep_num=7_seed=452168.png", "sheep_num=7_seed=452168.png"),
    row("ties", 7, 73878, "ties_num=7_seed=73878.png", "7__tie__seed=73878.png", "ties_num=7_seed=73878.png", "tie_num=7_seed=73878.png", "tie_num=7_seed=73878.png"),
]
MORE = [
    row("backpacks", 5, 733673, "backpacks_num=5_seed=733673.png", "5__backpack__seed=733673.png", "backpacks_num=5_seed=733673.png", "backpack_num=5_seed=733673.png", "backpack_num=5_seed=733673.png"),
    row("bears", 5, 533025, "bears_num=5_seed=533025.png", "5__bear__seed=533025.png", "bears_num=5_seed=533025.png", "bear_num=5_seed=533025.png", "bear_num=5_seed=533025.png"),
    row("cups", 5, 595835, "cups_num=5_seed=595835.png", "5__cup__seed=595835.png", "cups_num=5_seed=595835.png", "cup_num=5_seed=595835.png", "cup_num=5_seed=595835_vanilla.png"),
]
NOTES = {595835}

# Failure cases: CountRight does not produce the requested count.
BAD = B = ROOT / "bad_sample_pic"
BAD_CASES = [
    row("clocks", 4, 631857, "clock_num=4_seed=631857_vanilla.png", "4__clock__seed=631857.png",
        "clocks_num=4_seed=631857.png", "clock_num=4_seed=631857.png", "clock_num=4_seed=631857.png", BAD),
    row("apples", 5, 73943, "apple_num=5_seed=73943_vanilla.png", "5__apple__seed=73943.png",
        "apples_num=5_seed=73943.png", "apple_num=5_seed=73943.png", "apple_num=5_seed=73943.png", BAD),
    row("backpacks", 10, 559129, "backpack_num=10_seed=559129_vanilla.png", "10__backpack__seed=559560.png",
        "backpacks_num=10_seed=559129.png", "backpack_num=10_seed=559129.png", "backpack_num=10_seed=559129.png", BAD),
    row("birds", 10, 625203, "bird_num=10_seed=625203_vanilla.png", "10__bird__seed=625203.png",
        "birds_num=10_seed=625203.png", "bird_num=10_seed=625203.png", "bird_num=10_seed=625203.png", BAD),
]

WORDS = {3: "three", 4: "four", 5: "five", 7: "seven", 10: "ten"}
TILE, GAP, LABEL_W, HEAD_H, PAD = 320, 10, 240, 64, 24
ACCENT = (214, 69, 65)

def font(size, bold=False):
    helvetica = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if helvetica.is_file():
        return ImageFont.truetype(str(helvetica), size, index=1 if bold else 0)
    # Pillow resolves DejaVu Sans from standard Linux font directories.
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)

f_head = font(26, bold=True)
f_obj = font(28, bold=True)
f_sub = font(20)

def build(rows, name, note_seed=NOTES):
    OUT.mkdir(parents=True, exist_ok=True)
    W = PAD * 2 + LABEL_W + 5 * TILE + 4 * GAP
    H = PAD * 2 + HEAD_H + len(rows) * TILE + (len(rows) - 1) * GAP
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    x0 = PAD + LABEL_W
    for j, m in enumerate(METHODS):
        cx = x0 + j * (TILE + GAP) + TILE // 2
        ours = j == 4
        d.text((cx, PAD + HEAD_H // 2 - 4), m, font=f_head, anchor="mm",
               fill=ACCENT if ours else (40, 40, 40))
    for i, (obj, n, seed, paths) in enumerate(rows):
        y = PAD + HEAD_H + i * (TILE + GAP)
        d.text((PAD + LABEL_W - 20, y + TILE // 2 - 16), f"{WORDS[n]} {obj}".capitalize(),
               font=f_obj, anchor="rm", fill=(30, 30, 30))
        d.text((PAD + LABEL_W - 20, y + TILE // 2 + 18), f"seed {seed}",
               font=f_sub, anchor="rm", fill=(120, 120, 120))
        if seed in note_seed:
            d.text((PAD + LABEL_W - 20, y + TILE // 2 + 48), "kept unchanged",
                   font=f_sub, anchor="rm", fill=ACCENT)
        for j, p in enumerate(paths):
            box = (x0 + j * (TILE + GAP), y)
            if p is None:   # method output not available for this example
                d.rectangle([box[0], box[1], box[0] + TILE - 1, box[1] + TILE - 1], fill=(245, 245, 245))
                d.text((box[0] + TILE // 2, box[1] + TILE // 2), "n/a", font=f_sub, anchor="mm", fill=(150, 150, 150))
                continue
            with Image.open(p) as source:
                im = source.convert("RGB").resize((TILE, TILE), Image.LANCZOS)
            canvas.paste(im, box)
    # frame around Ours column
    ox = x0 + 4 * (TILE + GAP)
    d.rectangle([ox - 5, PAD + HEAD_H - 5, ox + TILE + 4, H - PAD + 4], outline=ACCENT, width=4)
    path = f"{OUT}/{name}.jpg"
    canvas.save(path, quality=88, optimize=True, progressive=True)
    print(path, canvas.size, round(os.path.getsize(path) / 1e6, 2), "MB")

if __name__ == "__main__":
    build(MAIN + MORE, "comparison_main")
    build(BAD_CASES, "comparison_bad_cases", note_seed=())
