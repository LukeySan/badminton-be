"""
The scoreboard overlay's image (Pillow), in the style of the app's scoreboard
(frontend docs/design/ScoreScored.dc.html): a dark rounded panel with one row per team,
the near team (near_name) first:

    [serving dot] [name ............] [games] [points]

The design's board is 12 px text; every size here is in ems of the overlay's font size
(`size` x frame height, like text overlays), from the design's pixels / 12:
  panel   rgba(25,25,35,0.88), radius 10 px, at least 180 px wide (wider for long
          names, up to the frame's safe area; then names end in "…")
  row     4 columns 10 px | name | 22 px | 30 px, gap 6 px, padding 5 px 8 px,
          a 1 px rgba(222,255,242,0.08) line between the rows
  dot     7 px, #FF3366, on the serving team's row
  name    12 px Manrope ExtraBold #DEFFF2 (Noto Sans Thai for Thai)
  games   12 px, centred, #9DB8AC
  points  14 px, right-aligned, #7FD69B for the team ahead, else #DEFFF2
Placed like text overlays: centred on (x, y), kept inside the safe margin.
"""

from typing import Any

from PIL import Image, ImageDraw

from caption_image import (
    MIN_FONT_PX,
    SUPERSAMPLE,
    OverlayImage,
    Run,
    _font,
    check_text_layout,
    clusters,
    drop_unsupported,
    font_runs,
    place,
    safe_margin,
)

EM = 1 / 12  # one design pixel, in ems
PAD_X, PAD_Y, GAP = 8 * EM, 5 * EM, 6 * EM
DOT_COL, DOT, GAMES_COL, POINTS_COL = 10 * EM, 7 * EM, 22 * EM, 30 * EM
POINTS_SIZE = 14 * EM
MIN_WIDTH, RADIUS, LINE = 180 * EM, 10 * EM, 1 * EM

PANEL = (0x19, 0x19, 0x23)
PANEL_ALPHA = round(0.88 * 255)
TEXT = (0xDE, 0xFF, 0xF2, 255)
GAMES = (0x9D, 0xB8, 0xAC, 255)
AHEAD = (0x7F, 0xD6, 0x9B, 255)
SERVING = (0xFF, 0x33, 0x66, 255)
# The row line, 8 % of #DEFFF2 over the panel (drawn opaque over it)
ROW_LINE = (*(round(p * 0.92 + c * 0.08) for p, c in zip(PANEL, TEXT, strict=False)),
            PANEL_ALPHA)  # fmt: skip
ELLIPSIS = "…"


def _width(runs: list[Run], px: int) -> float:
    return sum(_font(r.font, px).getlength(r.text) for r in runs)


def fit_name(name: str, px: int, room: float) -> list[Run]:
    """The name's font runs, cut at a grapheme cluster and ended with "…" when it is
    wider than `room` (CSS text-overflow: ellipsis)."""
    name = drop_unsupported(name) or "?"
    runs = font_runs(name)
    if _width(runs, px) <= room:
        return runs
    parts = clusters(name)
    while parts:
        parts.pop()
        runs = font_runs("".join(parts).rstrip() + ELLIPSIS)
        if _width(runs, px) <= room:
            return runs
    return font_runs(ELLIPSIS)


def _draw_runs(draw: ImageDraw.ImageDraw, left: float, baseline: float, runs: list[Run],
               px: int, fill: tuple[int, int, int, int]) -> None:  # fmt: skip
    for run in runs:
        font = _font(run.font, px)
        draw.text((left, baseline), run.text, font=font, fill=fill, anchor="ls")
        left += font.getlength(run.text)


def _digits(draw: ImageDraw.ImageDraw, x: float, baseline: float, text: str, px: int,
            fill: tuple[int, int, int, int], anchor: str) -> None:  # fmt: skip
    """Numbers with tabular figures where the layout engine supports features."""
    features = ["tnum"] if check_text_layout() else None
    draw.text((x, baseline), text, font=_font("Manrope-ExtraBold.ttf", px), fill=fill,
              anchor=anchor, features=features)  # fmt: skip


def render_scoreboard(
    board: dict[str, Any], frame_w: int, frame_h: int, x: float, y: float, size: float
) -> OverlayImage:
    """The board ({near_name, far_name, games_near, games_far, near, far, server}) as
    an image placed in a frame_w x frame_h output: text size `size` x frame height,
    centred on (x, y) (fractions), inside the safe margin."""
    px = max(MIN_FONT_PX, round(size * frame_h))
    points_px = round(POINTS_SIZE * px)
    pad_x, pad_y, gap = round(PAD_X * px), round(PAD_Y * px), round(GAP * px)
    dot_col, games_col = round(DOT_COL * px), round(GAMES_COL * px)
    points_col = round(POINTS_COL * px)
    line = max(1, round(LINE * px))
    margin = safe_margin(frame_w, frame_h)
    fixed = 2 * pad_x + dot_col + games_col + points_col + 3 * gap

    names = [str(board["near_name"]), str(board["far_name"])]
    natural = max(_width(font_runs(drop_unsupported(n) or "?"), px) for n in names)
    width = round(max(MIN_WIDTH * px, fixed + natural))
    width = min(width, frame_w - 2 * margin)
    name_room = width - fixed
    rows = [fit_name(n, px, name_room) for n in names]

    # Row height: the tallest line box (the 14 px points), plus padding and the line
    ascent_n, descent_n = _font("Manrope-ExtraBold.ttf", px).getmetrics()
    ascent_p, descent_p = _font("Manrope-ExtraBold.ttf", points_px).getmetrics()
    content = max(ascent_p + descent_p, ascent_n + descent_n)
    row_h = line + 2 * pad_y + content
    height = 2 * row_h

    serving = board.get("server")
    big = Image.new("RGBA", (width * SUPERSAMPLE, height * SUPERSAMPLE), (0, 0, 0, 0))
    draw_big = ImageDraw.Draw(big)
    draw_big.rounded_rectangle((0, 0, big.width - 1, big.height - 1),
                               radius=round(RADIUS * px * SUPERSAMPLE),
                               fill=(*PANEL, PANEL_ALPHA))  # fmt: skip
    dot = DOT * px * SUPERSAMPLE
    for k, team in enumerate(("near", "far")):
        if serving != team:
            continue
        cx = (pad_x + dot_col / 2) * SUPERSAMPLE
        cy = (k * row_h + line + pad_y + content / 2) * SUPERSAMPLE
        draw_big.ellipse((cx - dot / 2, cy - dot / 2, cx + dot / 2, cy + dot / 2),
                         fill=SERVING)  # fmt: skip
    image = big.resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)

    games = (int(board["games_near"]), int(board["games_far"]))
    points = (int(board["near"]), int(board["far"]))
    for k in range(2):
        top = k * row_h
        # The line between the rows (the design's border-top on every row; on the
        # first it only shows as a stripe along the rounded top edge, so not drawn)
        if k:
            draw.rectangle((0, top, width - 1, top + line - 1), fill=ROW_LINE)
        middle = top + line + pad_y + content / 2
        left = pad_x + dot_col + gap
        _draw_runs(draw, left, middle - (ascent_n + descent_n) / 2 + ascent_n,
                   rows[k], px, TEXT)  # fmt: skip
        games_x = left + name_room + gap + games_col / 2
        baseline_n = middle - (ascent_n + descent_n) / 2 + ascent_n
        _digits(draw, games_x, baseline_n, str(games[k]), px, GAMES, "ms")
        ahead = points[k] > points[1 - k]
        points_right = width - pad_x
        baseline_p = middle - (ascent_p + descent_p) / 2 + ascent_p
        _digits(draw, points_right, baseline_p, str(points[k]), points_px,
                AHEAD if ahead else TEXT, "rs")  # fmt: skip

    return OverlayImage(
        image,
        place(x * frame_w, width, frame_w, margin),
        place(y * frame_h, height, frame_h, margin),
    )
