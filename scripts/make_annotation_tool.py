"""Make a blinded sample of bins and an HTML page to label them by eye.

The labels are the ground truth for the bone segmentation of Step 02:

    python scripts/make_annotation_tool.py                      # HD-02, 200 bins
    python scripts/make_annotation_tool.py --out tool.html      # also writes the page

Sample (fixed seed, so it is the same for everyone):
- 150 bins drawn at random from all bins: their accuracy is an unbiased
  estimate for the whole section;
- 50 bins drawn from bins whose segmented bone fraction is 0.2-0.8: the hard
  cases at trabecular edges, reported separately.
The page never shows the segmentation, so the person labelling is blinded.

Save the page's CSV as data/annotations/<section>_bone_annotation.csv
(columns: barcode,label with label in bone / marrow / mixed / unsure);
Step 02 then reports the segmentation's accuracy against it.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from section_pipeline import load_section, section_files  # noqa: E402
from visium_methods import bin_area_fraction, fit_grid_basis, segment_bone_matrix  # noqa: E402


def make_sample(adata, fraction, n_random=150, n_boundary=50, seed=20261215):
    rng = np.random.default_rng(seed)
    idx = np.arange(adata.n_obs)
    random_idx = rng.choice(idx, n_random, replace=False)
    boundary_pool = np.setdiff1d(idx[(fraction > 0.2) & (fraction < 0.8)], random_idx)
    boundary_idx = rng.choice(boundary_pool, min(n_boundary, len(boundary_pool)), replace=False)
    sample = pd.DataFrame({
        "barcode": adata.obs_names[np.r_[random_idx, boundary_idx]],
        "stratum": ["random"] * len(random_idx) + ["boundary"] * len(boundary_idx),
    })
    return sample.sample(frac=1, random_state=1).reset_index(drop=True)  # shuffle, so strata are hidden


def crop_bin(rgb, centre, a, b, context_bins=2, scale=3):
    """Crop around a bin (context_bins on each side) and outline the bin's own footprint."""
    step = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
    half = (context_bins + 0.5) * step
    x0, y0 = int(round(centre[0] - half)), int(round(centre[1] - half))
    size = int(round(2 * half))
    img = Image.fromarray(rgb).crop((x0, y0, x0 + size, y0 + size)).resize((size * scale, size * scale), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    corners = [centre + du * a + dv * b for du, dv in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    pts = [((p[0] - x0) * scale, (p[1] - y0) * scale) for p in corners]
    draw.line(pts + [pts[0]], fill=(0, 200, 255), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="A labelling tool for spatial transcriptomics bins. Each card shows an H&E crop with one outlined square bin; the person marks it as bone, marrow, mixed or unsure with buttons or keys, then copies or saves the labels as CSV. Similar to an image annotation or ground-truth labelling app.">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fbfbf8,#15171c);--ink:light-dark(#14213d,#eef0f4);--muted:light-dark(#5a6372,#a7afbd);--card:light-dark(#ffffff,#1f232b);--line:light-dark(#d9d6ce,#353a45);--acc:#a8326a}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 'Noto Sans KR',system-ui,sans-serif}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
main{max-width:1100px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:30px;line-height:1.15;margin:0 0 6px}
p{margin:0 0 10px;color:var(--muted)}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,320px);gap:24px;align-items:start}
@media(max-width:760px){.wrap{grid-template-columns:minmax(0,1fr)}}
.stage{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;display:grid;gap:14px;justify-items:center}
.stage img{width:min(100%,480px);aspect-ratio:1;object-fit:contain;border-radius:8px;background:#fff}
.btns{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;width:100%}
button{font:inherit;font-size:16px;min-height:44px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.nav{display:flex;gap:8px;width:100%}.nav button{flex:1}
.side{display:grid;gap:12px}
.box{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.bar{height:10px;border-radius:5px;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
kbd{font:13px monospace;border:1px solid var(--line);border-radius:4px;padding:0 4px}
textarea{width:100%;height:120px;font:12px monospace;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:8px}
.k{font-size:14px;color:var(--muted)}
</style></head><body><main>
<h1>뼈 분할 정답 라벨링 · __SECTION__</h1>
<p>하늘색 사각형 하나가 빈 하나(56 µm)입니다. 사각형 면적의 절반 이상이 분홍색의 균질한 뼈 기질이면 <b>뼈</b>, 지방·세포·혈관 등 골수면 <b>골수</b>, 반반이면 <b>경계</b>, 판단이 어려우면 <b>모름</b>을 고르세요.</p>
<div class="wrap">
<section class="stage" aria-label="현재 빈">
<p id="pos" class="k"></p>
<img id="img" alt="H&E 이미지 조각, 가운데 하늘색 사각형이 라벨링할 빈">
<div class="btns" id="btns"></div>
<div class="nav"><button id="prev">← 이전</button><button id="next">다음 →</button></div>
</section>
<aside class="side">
<div class="box"><p id="count" style="color:var(--ink)"></p><div class="bar"><i id="fill"></i></div>
<p class="k" style="margin-top:10px">단축키: <kbd>B</kbd> 뼈 · <kbd>M</kbd> 골수 · <kbd>X</kbd> 경계 · <kbd>U</kbd> 모름 · <kbd>←</kbd><kbd>→</kbd> 이동. 라벨은 이 브라우저에 임시 저장됩니다.</p></div>
<div class="box"><p style="color:var(--ink)"><b>다 끝나면</b> CSV를 저장하거나 복사해서 <code>data/annotations/__SECTION___bone_annotation.csv</code>로 저장하세요.</p>
<div class="nav"><button id="save">CSV 저장</button><button id="copy">복사</button></div>
<p id="msg" class="k" style="margin-top:8px"></p>
<textarea id="csv" readonly aria-label="CSV 내용"></textarea></div>
</aside></div>
</main>
<script>
{
const ITEMS = __ITEMS__;
const KEY = "bone-annot-__SECTION__-v1";
const OPTS = [["bone","뼈","b"],["marrow","골수","m"],["mixed","경계","x"],["unsure","모름","u"]];
let labels = {}; try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = 0;
const $ = id => document.getElementById(id);
$("btns").innerHTML = OPTS.map(o => `<button data-v="${o[0]}">${o[1]} (${o[2].toUpperCase()})</button>`).join("");
function csv() { return "barcode,label\\n" + ITEMS.filter(t => labels[t.b]).map(t => t.b + "," + labels[t.b]).join("\\n") + "\\n"; }
function render() {
  const t = ITEMS[i];
  $("img").src = "data:image/jpeg;base64," + t.img;
  $("pos").textContent = `${i + 1} / ${ITEMS.length}`;
  for (const b of $("btns").children) b.classList.toggle("on", labels[t.b] === b.dataset.v);
  const n = ITEMS.filter(x => labels[x.b]).length;
  $("count").textContent = `라벨 ${n} / ${ITEMS.length}`;
  $("fill").style.width = (100 * n / ITEMS.length) + "%";
  $("csv").value = csv();
}
function setLabel(v) {
  labels[ITEMS[i].b] = v;
  try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {}
  if (i < ITEMS.length - 1) i++;
  render();
}
$("btns").addEventListener("click", e => { const v = e.target.closest("button")?.dataset.v; if (v) setLabel(v); });
$("prev").onclick = () => { i = Math.max(0, i - 1); render(); };
$("next").onclick = () => { i = Math.min(ITEMS.length - 1, i + 1); render(); };
document.addEventListener("keydown", e => {
  const o = OPTS.find(o => o[2] === e.key.toLowerCase());
  if (o) setLabel(o[0]);
  else if (e.key === "ArrowLeft") $("prev").click();
  else if (e.key === "ArrowRight") $("next").click();
});
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(csv()); $("msg").textContent = "복사했습니다."; }
  catch (e) { $("csv").select(); $("msg").textContent = "아래 상자의 내용을 직접 복사하세요."; }
};
let dl = null;
$("save").onclick = async () => {
  if (!dl) { $("msg").textContent = "여기서는 저장할 수 없습니다. 복사를 쓰세요."; return; }
  try { await dl.save({ filename: "__SECTION___bone_annotation.csv", data: csv() }); $("msg").textContent = "저장했습니다."; }
  catch (e) { $("msg").textContent = "저장하지 않았습니다. 복사를 쓰세요."; }
};
render();
if (window.claude && window.claude.use) window.claude.use("downloads").then(d => { dl = d; }).catch(() => {});
}
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="GSM9936742_HD-02")
    ap.add_argument("--out", help="also write the HTML labelling page here")
    args = ap.parse_args()
    section = args.prefix.split("_", 1)[1]
    files = section_files(ROOT / "data", args.prefix)
    adata = load_section(files)
    rgb = np.asarray(Image.open(files["image"]).convert("RGB"))
    rows, cols, xy = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy(), adata.obsm["spatial"]
    mask, _, _ = segment_bone_matrix(rgb)
    fraction = bin_area_fraction(mask, rows, cols, xy)
    sample = make_sample(adata, fraction)
    out_dir = ROOT / "data/annotations"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_dir / f"{section}_annotation_sample.csv", index=False)
    print(f"Sample: {len(sample)} bins -> data/annotations/{section}_annotation_sample.csv")
    if args.out:
        _, a, b, _ = fit_grid_basis(rows, cols, xy)
        pos = pd.Series(range(adata.n_obs), index=adata.obs_names)
        items = [{"b": bc, "img": crop_bin(rgb, xy[pos[bc]], a, b)} for bc in sample["barcode"]]
        html = (PAGE.replace("__ITEMS__", json.dumps(items).replace("<", "\\u003c"))
                .replace("__SECTION__", section).replace("__TITLE__", f"Bone labelling {section}"))
        Path(args.out).write_text(html, encoding="utf-8")
        print("Page:", args.out, f"({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
