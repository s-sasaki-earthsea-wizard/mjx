"""Replay a saved round record (State json) as step-by-step SVG frames.

For every decision point in the record, render the deciding player's view
as an SVG frame and describe the action taken. An index.html flipbook
(arrow-key navigation) is generated alongside the frames.

Opaque tiles (Washizu: the only copy hidden from other players) are
marked with '*' in the action captions.

Usage (inside the mjx-py container):
    PYTHONPATH=/work:/work/docker-build/pylib \
        python examples/washizu_replay.py washizu_logs/game017_round01.json
"""

import argparse
import html
import os

from mjx.state import State

TILE_TYPE_NAMES = (
    [f"m{i}" for i in range(1, 10)]
    + [f"p{i}" for i in range(1, 10)]
    + [f"s{i}" for i in range(1, 10)]
    + ["ew", "sw", "ww", "nw", "wd", "gd", "rd"]
)

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>{title}</title>
<style>
  body {{ font-family: sans-serif; text-align: center; background: #f5f5f0; }}
  img {{ max-height: 82vh; }}
  #caption {{ font-size: 1.1em; margin: 0.5em; }}
</style></head>
<body>
<div id="caption"></div>
<img id="frame" src="">
<div>Use &larr; / &rarr; keys or click left/right half of the image</div>
<script>
const frames = {frames};
const captions = {captions};
let i = 0;
function show() {{
  document.getElementById('frame').src = frames[i];
  document.getElementById('caption').textContent =
    `[${{i + 1}}/${{frames.length}}] ` + captions[i];
}}
document.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowRight') i = Math.min(i + 1, frames.length - 1);
  if (e.key === 'ArrowLeft') i = Math.max(i - 1, 0);
  show();
}});
document.getElementById('frame').addEventListener('click', (e) => {{
  const mid = e.target.getBoundingClientRect().left
    + e.target.getBoundingClientRect().width / 2;
  i = e.clientX < mid ? Math.max(i - 1, 0) : Math.min(i + 1, frames.length - 1);
  show();
}});
show();
</script>
</body>
</html>
"""


def tile_str(tile) -> str:
    """Readable tile name; '*' marks the opaque copy (offset 3)."""
    name = TILE_TYPE_NAMES[tile.id() // 4]
    return name + ("*" if tile.id() % 4 == 3 else "")


def describe(action) -> str:
    desc = f"seat {action.who()}: {action.type().name}"
    tile = action.tile()
    if tile is not None:
        desc += f" {tile_str(tile)}"
    open_ = action.open()
    if open_ is not None:
        desc += " [" + ",".join(tile_str(t) for t in open_.tiles()) + "]"
    return desc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_json", help="State json saved per round")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.splitext(args.record_json)[0] + "_replay"
    os.makedirs(out_dir, exist_ok=True)

    with open(args.record_json) as f:
        state = State(f.read())

    frames, captions = [], []
    for i, (obs, action) in enumerate(state.past_decisions()):
        frame = f"frame_{i:03d}.svg"
        obs.save_svg(os.path.join(out_dir, frame))
        frames.append(frame)
        captions.append(describe(action))

    # final board as the last frame
    state.save_svg(os.path.join(out_dir, "frame_end.svg"))
    frames.append("frame_end.svg")
    captions.append("round result")

    index = os.path.join(out_dir, "index.html")
    with open(index, "w") as f:
        f.write(
            HTML_TEMPLATE.format(
                title=html.escape(os.path.basename(args.record_json)),
                frames=frames,
                captions=captions,
            )
        )
    print(f"{len(frames)} frames -> {index}")


if __name__ == "__main__":
    main()
