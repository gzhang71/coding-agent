"""Draw docs/presentation/workflow.svg, then render workflow.jpg with headless Chrome + sips (macOS).

    python docs/presentation/make_workflow.py
"""
import html
import shutil
import subprocess
from pathlib import Path

W, H = 2400, 1600
HERE = Path(__file__).resolve().parent
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MEM = {"color": "#a86400", "tint": "#fbf3e4"}
REG = {"title": "Register once (Repositories page, or the first run or review on a repo)", "y": 120, "h": 230,
       "input": ("Repo URL", "or local path", "", ""),
       "boxes": [("Clone + image", "deps installed once,", "cached by dependency hash"),
                 ("Profile agent", "runs once: checks, rules", "and a map of the repo"),
                 ("Baseline checks", "existing violations", "recorded, never blamed")]}
LANES = [
    {"name": "CODE", "title": "Coding loop", "color": "#2f5bd3", "tint": "#eef2fc", "y": 370,
     "input": ("Repo + one of:", "bug description,", "Linear / Jira ticket,", "or none: find bugs"),
     "boxes": [("Repo memory", "map, conventions, notes", "from registration"),
               ("Task", "failing tests, analyst,", "your bug, or a ticket"),
               ("Coding agent", "one policy for fixes", "and features, sandboxed"),
               ("Check gate", "no new lint violations;", "one cleanup try"),
               ("Verify", "suite vs baseline; new tests", "must fail without the change"),
               ("Review agent", "features: a second agent", "rates risk, can stop auto-PR"),
               ("PR + ticket", "comment, move to review;", "notes go to memory")]},
    {"name": "REVIEW", "title": "Review loop", "color": "#7a3fb8", "tint": "#f4eefb", "y": 700,
     "input": ("PR URL", "or the watcher:", "review requests,", "new commits"),
     "boxes": [("Fetch PR + context", "files, CI, discussion,", "linked issues, history"),
               ("Repo memory", "map, conventions, notes", "from registration"),
               ("Signals", "CI (base-aware), tests base", "vs PR, coverage, lint gate"),
               ("Reviewer agent", "one pass, or correctness /", "tests / security passes"),
               ("Verify claims", "each bug claim reproduced;", "unconfirmed -> question"),
               ("Your voice", "AI-tell check,", "editor rewrite"),
               ("Decide + post", "10 hard rules + earned trust", "-> approve or comment")]},
    {"name": "TRAIN", "title": "Evaluate + train loop", "color": "#1f7a4d", "tint": "#ecf6f0", "y": 1030,
     "input": ("demos + seed set,", "feature instances", "from ticket PRs,", "seeded PRs"),
     "boxes": [("Split + evaluate", "repo-disjoint frozen test;", "hidden-test grader"),
               ("Runs + dashboard", "every episode, pass rate,", "usage and cost"),
               ("Difficulty weights", "pass rate p -> gap /", "learning / mastered"),
               ("Teacher data", "rejection-sampled distill,", "on-policy relabel, augment"),
               ("SFT on LoRA", "r 64, alpha 128, all-linear;", "weight max(0.2, 1 - p)"),
               ("DPO", "teacher vs student", "pairs, beta 0.1"),
               ("RL (GRPO)", "coding: bugs + features", "review: PRs + outcomes")]},
]
LANE_H, BOX_W, BOX_H, X0, STEP = 310, 252, 150, 352, 288
TRUNK_X = X0 + 2 * STEP + BOX_W + (STEP - BOX_W) / 2      # in the gap between boxes 3 and 4


def t(x, y, s, size=22, weight=400, fill="#1d1d1b", anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{html.escape(s)}</text>')


def arrow(x1, y1, x2, y2, color="#6b6b66", dash=False, width=3):
    d = ' stroke-dasharray="10 8"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d} marker-end="url(#a)"/>'


def path(d, color, width=3):
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="10 8" marker-end="url(#a)"/>'


def box(out, bx, iy, n, title, l1, l2, c):
    out.append(f'<rect x="{bx}" y="{iy}" width="{BOX_W}" height="{BOX_H}" rx="16" fill="#ffffff" stroke="{c}" stroke-width="2.5"/>')
    out.append(f'<rect x="{bx}" y="{iy}" width="{BOX_W}" height="10" rx="5" fill="{c}"/>')
    out.append(t(bx + 24, iy + 34, f"{n}", 18, 700, c, "start"))
    out.append(t(bx + BOX_W / 2, iy + 66, title, 23, 700))
    out.append(t(bx + BOX_W / 2, iy + 100, l1, 17.5, 400, "#55554f"))
    out.append(t(bx + BOX_W / 2, iy + 126, l2, 17.5, 400, "#55554f"))


def pill(out, iy, lines, c):
    out.append(f'<rect x="70" y="{iy}" width="236" height="{BOX_H}" rx="75" fill="#ffffff" stroke="{c}" stroke-width="2.5" stroke-dasharray="8 6"/>')
    lines = [x for x in lines if x]
    top = iy + BOX_H / 2 - (len(lines) - 1) * 14 + 7
    for k, line in enumerate(lines):
        out.append(t(188, top + k * 28, line, 21, 600 if k == 0 else 400, "#1d1d1b" if k == 0 else "#55554f"))
    out.append(arrow(306, iy + BOX_H / 2, X0 - 6, iy + BOX_H / 2, c))


def svg() -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#6b6b66"/></marker></defs>',
           f'<rect width="{W}" height="{H}" fill="#fbfbf9"/>',
           t(60, 78, "coding-agent: how the pieces fit", 44, 700, anchor="start"),
           t(W - 60, 78, "each repo is profiled once; its memory is shared by the coding and review loops", 24, 400,
             "#6b6b66", "end")]
    # registration lane and the repo memory it produces
    c, y = MEM["color"], REG["y"]
    out.append(f'<rect x="40" y="{y}" width="{W - 80}" height="{REG["h"]}" rx="22" fill="{MEM["tint"]}" stroke="{c}" stroke-opacity=".35" stroke-width="2"/>')
    out.append(t(70, y + 40, REG["title"], 26, 700, c, "start"))
    iy = y + 62
    pill(out, iy, REG["input"], c)
    for i, (title, l1, l2) in enumerate(REG["boxes"]):
        bx = X0 + i * STEP
        box(out, bx, iy, i + 1, title, l1, l2, c)
        out.append(arrow(bx + BOX_W, iy + BOX_H / 2, bx + STEP - 6, iy + BOX_H / 2, c))
    mx, mw = X0 + 3 * STEP, 3 * STEP + BOX_W
    out.append(f'<rect x="{mx}" y="{iy}" width="{mw}" height="{BOX_H}" rx="18" fill="{c}"/>')
    out.append(t(mx + 30, iy + 46, "Repo memory", 30, 700, "#ffffff", "start"))
    out.append(t(mx + 30, iy + 84, "profile: repo map + conventions (checks, rules, your rules)", 19, 400, "#fff3dd", "start"))
    out.append(t(mx + 30, iy + 110, "notes from finished runs: what changed, what broke, review flags, dismissed findings", 19, 400, "#fff3dd", "start"))
    out.append(t(mx + 30, iy + 136, "read by the coding, analysis and review agents · you can delete a wrong note", 19, 400, "#fff3dd", "start"))
    mem_bottom = iy + BOX_H

    for lane in LANES:
        y, c = lane["y"], lane["color"]
        out.append(f'<rect x="40" y="{y}" width="{W - 80}" height="{LANE_H}" rx="22" fill="{lane["tint"]}" stroke="{c}" stroke-opacity=".35" stroke-width="2"/>')
        out.append(t(70, y + 44, lane["title"], 28, 700, c, "start"))
        iy = y + 64
        lane["iy"] = iy
        pill(out, iy, lane["input"], c)
        for i, (title, l1, l2) in enumerate(lane["boxes"]):
            bx = X0 + i * STEP
            box(out, bx, iy, i + 1, title, l1, l2, MEM["color"] if title == "Repo memory" else c)
            if i < len(lane["boxes"]) - 1:
                out.append(arrow(bx + BOX_W, iy + BOX_H / 2, bx + STEP - 6, iy + BOX_H / 2, c))
        fy = iy + BOX_H + 46
        first, last = X0 + BOX_W / 2, X0 + 6 * STEP + BOX_W / 2
        if lane["name"] == "CODE":
            out.append(t(TRUNK_X + 40, fy + 6, "a fix or feature per PR, each from the original commit; "
                                               "the ticket hears about it", 20, 400, c, "start"))
            continue
        loop_text = {"REVIEW": "learning: your edits -> voice samples · dropped comments -> \"don't flag this\" · unchanged drafts -> trust",
                     "TRAIN": "next round: new pass rates and curriculum · trained adapters serve the coding agent and the review agent"}[lane["name"]]
        out.append(f'<path d="M{last},{iy + BOX_H} L{last},{fy} L{first},{fy} L{first},{iy + BOX_H + 8}" fill="none" '
                   f'stroke="{c}" stroke-width="2.5" stroke-dasharray="10 8" marker-end="url(#a)"/>')
        out.append(f'<rect x="{W / 2 - 600}" y="{fy - 20}" width="1200" height="38" rx="19" fill="{lane["tint"]}"/>')
        out.append(t(W / 2, fy + 8, loop_text, 20, 600, c))

    # memory -> the agents that read it (one trunk in the gap between boxes, two branches)
    code, review = LANES[0], LANES[1]
    mc = MEM["color"]
    code_x, review_x = X0 + BOX_W / 2, X0 + STEP + BOX_W / 2
    yb1, yb2 = (code["y"] + code["iy"]) / 2, (review["y"] + review["iy"]) / 2
    out.append(f'<path d="M{mx},{mem_bottom - 40} L{TRUNK_X},{mem_bottom - 40} L{TRUNK_X},{yb2}" fill="none" '
               f'stroke="{mc}" stroke-width="3" stroke-dasharray="10 8"/>')
    out.append(path(f"M{TRUNK_X},{yb1} L{code_x},{yb1} L{code_x},{code['iy'] - 4}", mc))
    out.append(path(f"M{TRUNK_X},{yb2} L{review_x},{yb2} L{review_x},{review['iy'] - 4}", mc))
    out.append(t(TRUNK_X - 18, yb1 - 10, "read", 18, 600, mc, "end"))
    # finished runs -> notes
    nx = X0 + 6 * STEP + BOX_W / 2
    out.append(path(f"M{nx},{code['iy']} L{nx},{mem_bottom + 4}", mc))
    out.append(t(nx + 14, (mem_bottom + code["iy"]) / 2 + 6, "notes", 18, 600, mc, "start"))

    # shared layer
    by = 1410
    out.append(t(60, by - 16, "Shared by every loop", 26, 700, "#1d1d1b", "start"))
    shared = [("Agent runtime", "run_agent loop · one action space for all", "bash, view_file, str_replace, create_file, search, run_tests, submit"),
              ("Docker sandbox", "private repo copy with a baseline commit · --network none", "4 GB · 256 processes · 2 CPUs · no-new-privileges · host uid"),
              ("Models through the LLM cache", "teacher: Claude Opus 5.5 · student: 30B MoE on Fireworks", "replayed calls are free · observations normalized for paired runs")]
    sw = (W - 80 - 2 * 40) / 3
    for i, (a, b, c2) in enumerate(shared):
        sx = 40 + i * (sw + 40)
        out.append(f'<rect x="{sx}" y="{by}" width="{sw}" height="160" rx="18" fill="#1d1d1b"/>')
        out.append(t(sx + sw / 2, by + 52, a, 28, 700, "#ffffff"))
        out.append(t(sx + sw / 2, by + 96, b, 19, 400, "#d8d8d2"))
        out.append(t(sx + sw / 2, by + 128, c2, 19, 400, "#d8d8d2"))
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
