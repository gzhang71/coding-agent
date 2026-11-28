"""Draw docs/presentation/workflow.svg, then render workflow.jpg with headless Chrome + sips (macOS).

    python docs/presentation/make_workflow.py
"""
import html
import shutil
import subprocess
from pathlib import Path

W, H = 2400, 1560
HERE = Path(__file__).resolve().parent
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
LANES = [
    {"name": "FIX", "title": "Fix loop", "color": "#2f5bd3", "tint": "#eef2fc", "y": 130,
     "input": ("GitHub repo URL", "or local path", "+ optional bug", "description"),
     "boxes": [("Clone + image", "deps installed once,", "cached by dependency hash"),
               ("Conventions profile", "lint / format / type checks,", "baseline + written rules"),
               ("Find bugs", "failing tests · analyst +", "reviewer agents · or yours"),
               ("Fix agent", "tools in the sandbox,", "spec check + submit gate"),
               ("Check gate", "no new lint violations;", "one cleanup try"),
               ("Verify", "target tests pass,", "nothing that passed breaks"),
               ("Pull request", "auto for verified and", "high-confidence fixes")]},
    {"name": "REVIEW", "title": "Review loop", "color": "#7a3fb8", "tint": "#f4eefb", "y": 510,
     "input": ("PR URL", "or the watcher:", "review requests,", "new commits"),
     "boxes": [("Fetch PR + context", "files, CI, discussion,", "linked issues, history"),
               ("Head + merge base", "two checkouts in the", "same sandbox image"),
               ("Signals", "CI (base-aware), tests base", "vs PR, coverage, lint gate"),
               ("Reviewer agent", "one pass, or correctness /", "tests / security passes"),
               ("Verify claims", "each bug claim reproduced;", "unconfirmed -> question"),
               ("Your voice", "AI-tell check,", "editor rewrite"),
               ("Decide + post", "10 hard rules + earned trust", "-> approve or comment")]},
    {"name": "TRAIN", "title": "Evaluate + train loop", "color": "#1f7a4d", "tint": "#ecf6f0", "y": 890,
     "input": ("10k engineer", "demos + seed", "set (100)", ""),
     "boxes": [("Split + evaluate", "repo-disjoint frozen test;", "hidden-test grader"),
               ("Runs + dashboard", "every episode, pass rate,", "usage and cost"),
               ("Difficulty weights", "pass rate p -> gap /", "learning / mastered"),
               ("Teacher data", "rejection-sampled distill,", "on-policy relabel, augment"),
               ("SFT on LoRA", "r 64, alpha 128, all-linear;", "weight max(0.2, 1 - p)"),
               ("DPO", "teacher vs student", "pairs, beta 0.1"),
               ("RL", "shaped reward, repro bonus,", "clipped policy gradient")]},
]
LANE_H, BOX_W, BOX_H, X0, STEP = 330, 252, 150, 352, 288


def t(x, y, s, size=22, weight=400, fill="#1d1d1b", anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{html.escape(s)}</text>')


def arrow(x1, y1, x2, y2, color="#6b6b66", dash=False, width=3):
    d = ' stroke-dasharray="10 8"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d} marker-end="url(#a)"/>'


def svg() -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#6b6b66"/></marker></defs>',
           f'<rect width="{W}" height="{H}" fill="#fbfbf9"/>',
           t(60, 78, "coding-agent: how the pieces fit", 44, 700, anchor="start"),
           t(W - 60, 78, "three loops on one agent runtime, sandbox and model layer", 24, 400, "#6b6b66", "end")]
    for lane in LANES:
        y, c = lane["y"], lane["color"]
        out.append(f'<rect x="40" y="{y}" width="{W - 80}" height="{LANE_H}" rx="22" fill="{lane["tint"]}" stroke="{c}" stroke-opacity=".35" stroke-width="2"/>')
        out.append(t(70, y + 48, lane["title"], 28, 700, c, "start"))
        # input pill
        iy = y + 80
        out.append(f'<rect x="70" y="{iy}" width="236" height="{BOX_H}" rx="75" fill="#ffffff" stroke="{c}" stroke-width="2.5" stroke-dasharray="8 6"/>')
        for k, line in enumerate(lane["input"]):
            out.append(t(188, iy + 48 + k * 28, line, 21, 600 if k == 0 else 400, "#1d1d1b" if k == 0 else "#55554f"))
        out.append(arrow(306, iy + BOX_H / 2, X0 - 6, iy + BOX_H / 2, c))
        for i, (title, l1, l2) in enumerate(lane["boxes"]):
            bx = X0 + i * STEP
            out.append(f'<rect x="{bx}" y="{iy}" width="{BOX_W}" height="{BOX_H}" rx="16" fill="#ffffff" stroke="{c}" stroke-width="2.5"/>')
            out.append(f'<rect x="{bx}" y="{iy}" width="{BOX_W}" height="10" rx="5" fill="{c}"/>')
            out.append(t(bx + 24, iy + 34, f"{i + 1}", 18, 700, c, "start"))
            out.append(t(bx + BOX_W / 2, iy + 66, title, 23, 700))
            out.append(t(bx + BOX_W / 2, iy + 100, l1, 17.5, 400, "#55554f"))
            out.append(t(bx + BOX_W / 2, iy + 126, l2, 17.5, 400, "#55554f"))
            if i < len(lane["boxes"]) - 1:
                out.append(arrow(bx + BOX_W, iy + BOX_H / 2, bx + STEP - 6, iy + BOX_H / 2, c))
        # feedback loops under the boxes
        fy = iy + BOX_H + 50
        first, last = X0 + BOX_W / 2, X0 + 6 * STEP + BOX_W / 2
        loop_text = {"FIX": "fixes run in parallel; each PR is based on the original commit and applies on its own",
                     "REVIEW": "learning: your edits -> voice samples · dropped comments -> \"don't flag this\" · unchanged drafts -> trust",
                     "TRAIN": "next round: the fine-tuned student's rollouts reset the pass rates and the curriculum"}[lane["name"]]
        if lane["name"] == "FIX":
            out.append(t(W / 2, fy + 10, loop_text, 20, 400, c))
        else:
            out.append(f'<path d="M{last},{iy + BOX_H} L{last},{fy} L{first},{fy} L{first},{iy + BOX_H + 8}" fill="none" '
                       f'stroke="{c}" stroke-width="2.5" stroke-dasharray="10 8" marker-end="url(#a)"/>')
            out.append(f'<rect x="{W / 2 - 560}" y="{fy - 20}" width="1120" height="38" rx="19" fill="{lane["tint"]}"/>')
            out.append(t(W / 2, fy + 8, loop_text, 20, 600, c))
    # shared layer
    by = 1300
    out.append(t(60, by - 18, "Shared by every loop", 26, 700, "#1d1d1b", "start"))
    shared = [("Agent runtime", "run_agent loop · one action space for all", "bash, view_file, str_replace, create_file, search, run_tests, submit"),
              ("Docker sandbox", "private repo copy with a baseline commit · --network none", "4 GB · 256 processes · 2 CPUs · no-new-privileges · host uid"),
              ("Models through the LLM cache", "teacher: Claude Opus 5.5 · student: 30B MoE on Fireworks", "replayed calls are free · observations normalized for paired runs")]
    sw = (W - 80 - 2 * 40) / 3
    for i, (a, b, c2) in enumerate(shared):
        sx = 40 + i * (sw + 40)
        out.append(f'<rect x="{sx}" y="{by}" width="{sw}" height="200" rx="18" fill="#1d1d1b"/>')
        out.append(t(sx + sw / 2, by + 62, a, 28, 700, "#ffffff"))
        out.append(t(sx + sw / 2, by + 112, b, 19, 400, "#d8d8d2"))
        out.append(t(sx + sw / 2, by + 146, c2, 19, 400, "#d8d8d2"))
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    svg_path, png, jpg = HERE / "workflow.svg", HERE / "_workflow.png", HERE / "workflow.jpg"
    svg_path.write_text(svg())
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    page = HERE / "_workflow.html"
    page.write_text(f'<html><body style="margin:0">{svg_path.read_text()}</body></html>')
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    "--force-device-scale-factor=1", f"--screenshot={png}", page.as_uri()],
                   check=True, capture_output=True, timeout=120)
    subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "92", str(png), "--out", str(jpg)],
                   check=True, capture_output=True)
    png.unlink()
    page.unlink()
    print(f"wrote {svg_path} and {jpg}")


if __name__ == "__main__":
    main()
