"""The ICLR acceptance post: the paper's OpenReview header and its decision box above the corner-unfolding animation,
laid out like an OpenReview page (17 Dec 2026; John: "incorporate these screenshots ... into the gif ... This is intended
to be the ICLR acceptance announcement post").

Layout, top to bottom, on OpenReview's page colour BG:
- the two screenshots, scaled to the GIF's width less MARGIN on each side;
- a thin rule;
- the post GIF of fig1c_movie_post_scan, in any of its STYLEs. Its white is tinted to BG (each pixel times BG / 255:
  exact for white, and within a level for the near-black text). It has no title of its own (fig1c_movie_post.TITLE;
  John, 17 Dec: "remove the 'Independence must be...' title"); one, if set, is a section heading in regular weight, so
  it does not compete with the paper's title above it.
The screenshots are not in the repository: pass them as files (OpenReview's page for the paper, cropped to the header,
and to the Paper Decision box). The GIF's palette is the animation's (fig1c_movie_post_scan.quantize) plus the
screenshots' own, median cut to SHOT_COLOURS (no dithering).

    python main/REPLICATION/claude_plots/fig1c_movie_announce.py header.png decision.png out.gif [STYLE] [NAME=VALUE ...]

NAME=VALUE sets one of fig1c_movie_post_scan's settings (a Python literal) first. The 17 Dec 2026 versions:
    iclr_announcement_single_grid.gif         STYLE runs_pooled
    iclr_announcement_grids_per_env.gif       STYLE runs_pooled_env
    iclr_announcement_particles.gif           STYLE runs_pooled_dots
    iclr_announcement_weighted_grid.gif       STYLE runs_pooled_weighted
    iclr_announcement_A_fr_gradient.gif       STYLE fr
    iclr_announcement_C_fr_opacity_per_step.gif   STYLE position_fr FR_BINARY=False
    iclr_announcement_weighted_grids_per_env.gif     STYLE runs_pooled_weighted_env
    iclr_announcement_grids_per_env_5pct.gif         STYLE runs_pooled_env ENV_Q=0.05
    iclr_announcement_particles_opaque_small.gif     STYLE runs_pooled_dots DOT_RUN_ALPHA=1.0 DOT_RUN_PX=1.0
    iclr_announcement_particles_opaque_1pct.gif      STYLE runs_pooled_dots DOT_RUN_ALPHA=1.0 POOL_Q=0.01
and without the diagonal split (18 Dec: low regret gray, high regret in colour, both everywhere):
    iclr_announcement_gray_single_grid.gif     STYLE runs_pooled GRAY_LOW=True
    iclr_announcement_gray_weighted_grid.gif   STYLE runs_pooled_weighted GRAY_LOW=True
    iclr_announcement_gray_grids_per_env.gif   STYLE runs_pooled_env GRAY_LOW=True
    iclr_announcement_gray_particles.gif       STYLE runs_pooled_dots GRAY_LOW=True
and their 18 Dec variants (GRAY_LOW=True with each):
    iclr_announcement_gray_weighted_faces.gif      runs_pooled_weighted "WEIGHT_B=(2.0, 1.0)" GRAY_ON_TOP=True
                                                   COLOR_AS='"faces"'
    iclr_announcement_gray_weighted_vertices.gif   runs_pooled_weighted "WEIGHT_B=(2.0, 1.0)" COLOR_AS='"nodes"'
                                                   POOL_NODE=6.0
    iclr_announcement_gray_weighted_behind.gif     runs_pooled_weighted "WEIGHT_B=(2.0, 1.0)" GRAY_ON_TOP=True
    iclr_announcement_gray_weighted_b2.gif         runs_pooled_weighted "WEIGHT_B=(2.0, 1.0)"
    iclr_announcement_gray_single_vertices_<q>pct.gif   runs_pooled POOL_Q=<q / 100> GRAY_AS='"nodes"'
                                                   COLOR_AS='"nodes"' POOL_NODE=6.0 GRAY_NODE=9.0
    iclr_announcement_gray_grids_per_env_ontop_<q>pct.gif   runs_pooled_env ENV_Q=<q / 100> GRAY_ON_TOP=True
and with the steadier weighting (low class (1 - u)^60 by FR over the last 3 steps; with each: runs_pooled_weighted
GRAY_LOW=True WEIGHT_LOW_POW=60 FR_WINDOW=3):
    iclr_announcement_gray_weighted_steady.gif           (colour edges over grey edges)
    iclr_announcement_gray_weighted_steady_faces15.gif   COLOR_AS='"edges+faces"' FACE_ALPHA=0.15
    iclr_announcement_gray_weighted_steady_faces25.gif   COLOR_AS='"edges+faces"' FACE_ALPHA=0.25
    iclr_announcement_gray_weighted_steady_rings.gif     GRAY_AS='"nodes"' COLOR_AS='"nodes"' LOW_COLORED=True
                                                         LOW_RING=True GRAY_NODE=10.0 POOL_NODE=5.0
    iclr_announcement_gray_weighted_steady_rings_high.gif   as rings, but LOW_RING=False HIGH_RING=True
                                                         GRAY_NODE=5.0 POOL_NODE=10.0
    iclr_announcement_gray_weighted_steady_black.gif     GRAY_AS='"nodes"' COLOR_AS='"nodes"' "GRAY_INK=(0.0, 0.0, 0.0)"
                                                         GRAY_NODE=6.0 POOL_NODE=6.0
    no lattice, the low class thin and dashed (with each: LATTICE=False GRAY_DASH='"dashed"' GRAY_WIDE=0.55):
    iclr_announcement_gray_weighted_dashed.gif           "GRAY_INK=(0.35, 0.35, 0.35)"
    iclr_announcement_gray_weighted_dashed_faces.gif     "GRAY_INK=(0.35, 0.35, 0.35)" GRAY_ON_TOP=True
                                                         COLOR_AS='"edges+faces"' FACE_ALPHA=0.2
    iclr_announcement_gray_weighted_dashed_black_faces.gif   "GRAY_INK=(0.0, 0.0, 0.0)" GRAY_ON_TOP=True
                                                         COLOR_AS='"faces"' FACE_ALPHA=0.25
    iclr_announcement_gray_weighted_dashed_black_edges_faces.gif   "GRAY_INK=(0.0, 0.0, 0.0)" GRAY_ON_TOP=True
                                                         COLOR_AS='"edges+faces"' FACE_ALPHA=0.2
    rings joined by dotted lines, no lattice (with each: LATTICE=False GRAY_AS='"nodes"' COLOR_AS='"nodes"'
    LOW_COLORED=True HIGH_RING=True GRAY_NODE=5.0 POOL_NODE=10.0 "HIGH_LINK=(0, (1, 2))"):
    iclr_announcement_gray_weighted_rings_dotted.gif        (the lattice's grey)
    iclr_announcement_gray_weighted_rings_dotted_dark.gif   "LINK_INK=(0.45, 0.45, 0.45)"
From all 18,000 runs per location (18 Dec), with the steadier weighting (WEIGHT_LOW_POW=60 FR_WINDOW=3) and GRAY_LOW=True
unless split:
    iclr_announcement_new_watercolour.gif   LATTICE=False GRAY_ON_TOP=True COLOR_AS='"faces"' FACE_ALPHA=0.3 GRAY_WIDE=0.45
                                            "GRAY_INK=(0.0, 0.0, 0.0)"
    iclr_announcement_new_thin_wire.gif     LATTICE=False GRAY_WIDE=0.45 "GRAY_INK=(0.55, 0.55, 0.55)"
                                            COLOR_AS='"edges+faces"' FACE_ALPHA=0.25 POOL_NODE=0.0 POOL_LW=1.6
    iclr_announcement_new_split_clean.gif   (split, GRAY_LOW off) LATTICE=False POOL_NODE=0.0 POOL_LW=1.6
Split versions count a midline location's runs in both halves, wherever they land (18 Dec; before, in neither):
    iclr_announcement_split_clean_midline.gif   (split) WEIGHT_LOW_POW=60 FR_WINDOW=3 LATTICE=False POOL_NODE=0.0
                                                POOL_LW=1.6
    iclr_announcement_single_grid_midline.gif   STYLE runs_pooled POOL_Q=0.05
    compare_data_10k_vs_18k.gif: ..._dashed_black_edges_faces with POOL_MAX_ROUND=4 over the same with every round
The clean split cut any of 8 ways (18 Dec): the clean split's settings (runs_pooled_weighted WEIGHT_LOW_POW=60
FR_WINDOW=3 LATTICE=False POOL_NODE=0.0 POOL_LW=1.6) with "SPLIT=('<line>', <side>)" [SPLIT_FACES=0.2], e.g.
    iclr_announcement_split_low_top_faces.gif   "SPLIT=('horizontal', -1)" SPLIT_FACES=0.2
More from 18 Dec (each with the steadier weighting unless noted; GIFs rendered before the timing and axis-label
change re-saved with the faster timing):
    iclr_announcement_gray_weighted_rings_grey.gif        GRAY_LOW=True LATTICE=False GRAY_AS='"nodes"' COLOR_AS='"nodes"'
        LOW_COLORED=True HIGH_RING=True GRAY_NODE=5.0 POOL_NODE=10.0 "HIGH_LINK=(0, (1, 2))" "LINK_INK=(0.45, 0.45, 0.45)"
        "HIGH_NODE_INK=(0.45, 0.45, 0.45)"
    iclr_announcement_gray_weighted_black_dots_rings.gif  as above but LOW_RING=True HIGH_RING=False GRAY_NODE=10.0
        POOL_NODE=5.0 "HIGH_NODE_INK=(0.0, 0.0, 0.0)"
    iclr_announcement_particles_18k.gif                   STYLE runs_pooled_dots DOT_RUN_ALPHA=0.06 (all 18,000 runs)
    iclr_announcement_nosplit_plain_low.gif               GRAY_LOW=True LATTICE=False POOL_NODE=0.0 POOL_LW=1.6
        COLOR_AS='"edges+faces"' FACE_ALPHA=0.2 "GRAY_INK=(0.5, 0.5, 0.5)" GRAY_WIDE=0.625
    iclr_announcement_two_rows_*.gif                      fig1c_movie_rows.py of two of these
Later on 18 Dec, with C = runs_pooled_weighted GRAY_LOW=True WEIGHT_LOW_POW=60 FR_WINDOW=3 LATTICE=False POOL_NODE=0.0
POOL_LW=1.6 and D = runs_pooled_dots POOL_Q=0.1 DOT_COLOR='"distance"' DIST_CMAP='"cividis"' (log scale, 0.2 - 2 steps):
    iclr_announcement_black_dots_filled_rings.gif   the black dots and rings above, RING_FILL=0.3
    iclr_announcement_particles_10pct.gif           runs_pooled_dots POOL_Q=0.1 DOT_RUN_PX=2.0 DOT_RUN_ALPHA=0.04
    iclr_announcement_particles_distance_5px.gif    D DOT_RUN_PX=5.0 DOT_RUN_ALPHA=0.15
    iclr_announcement_two_rows_high_low.gif         rows C GRAY_AS='"none"' COLOR_AS='"edges+faces"' FACE_ALPHA=0.2
        and C COLOR_AS='"none"' GRAY_AS='"edges"' "GRAY_INK=(0.5, 0.5, 0.5)" GRAY_WIDE=0.625
    iclr_announcement_two_rows_high_low_planes.gif  the same, below GRAY_AS='"edges+faces"' GRAY_FACE_ALPHA=0.2
    iclr_announcement_two_rows_high_low_esn10k.gif  the planes version with ESN_10K=True LSTM_200=True, and below
        WEIGHT_LOW_POW=20 (the 10k ESN's few runs so far)
    iclr_announcement_two_rows_distance.gif         rows D DOT_RUN_PX=5.0 DOT_RUN_ALPHA=0.15 GRAY_LOW=True
        DOT_SHOW='"high"' and '"low"', composed with "distance"
Parameter-matched (the Supplement's pair: the N = 10,000 ESN on the runs fig1c_esn10k_runs.py has replayed it on, 450
per location on 18 Dec, and the 200-unit LSTM on all 18,000; with each: runs_pooled_weighted ESN_10K=True
LSTM_200=True WEIGHT_LOW_POW=60 FR_WINDOW=3):
    iclr_announcement_matched_split.gif          LATTICE=False POOL_NODE=0.0 POOL_LW=1.6
    iclr_announcement_matched_gray.gif           GRAY_LOW=True
    iclr_announcement_matched_black_dashes.gif   GRAY_LOW=True LATTICE=False GRAY_DASH='"dashed"' GRAY_WIDE=0.55
        "GRAY_INK=(0.0, 0.0, 0.0)" GRAY_ON_TOP=True COLOR_AS='"edges+faces"' FACE_ALPHA=0.2
An MP4 for LinkedIn from any of them (2x, nearest neighbour; 25 fps, keeping the GIF's timing):
    ffmpeg -i in.gif -vf "scale=iw*2:ih*2:flags=neighbor" -fps_mode cfr -r 25 -c:v libx264 -preset slow -crf 16 \
        -tune animation -pix_fmt yuv420p -movflags +faststart out.mp4
with every run fig1c_more_runs.py had collected when each was rendered (4 rounds, then a second collection of 4 more
rounds running from 18 Dec).
"""
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig1c_movie_post as fp                                                    # noqa: E402
import fig1c_movie_post_scan as ps                                               # noqa: E402

BG = (255, 254, 250)                              # OpenReview's page colour
MARGIN, GAP, RULE = 20, 10, (226, 224, 220)       # screenshots' side margin; space between the blocks; the rule's colour
SHOT_COLOURS = 140                                # palette entries for the screenshots
TITLE_PX = 32                                     # the hook, as a section heading


def header(paths, width):
    """the screenshots stacked on BG, each scaled to `width - 2 MARGIN`, then a rule: (h, width, 3) uint8"""
    blocks = [np.full((GAP, width, 3), BG, np.uint8)]
    for p in paths:
        im = Image.open(p).convert("RGB")
        w = width - 2 * MARGIN
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        row = np.full((im.height, width, 3), BG, np.uint8)
        row[:, MARGIN:MARGIN + w] = np.asarray(im)
        blocks += [row, np.full((GAP, width, 3), BG, np.uint8)]
    rule = np.full((1 + GAP, width, 3), BG, np.uint8)
    rule[0, MARGIN:width - MARGIN] = RULE
    return np.concatenate(blocks + [rule])


def main(header_path, decision_path, dst, style="jumps"):
    ps.STYLE = style
    fp.TITLE_WEIGHT, fp.SIZE["title"] = "normal", TITLE_PX
    frames = ps.quantize(ps.render())                                            # the animation's own palette
    tint = np.array(BG, np.float64) / 255
    frames = [np.round(f * tint).astype(np.uint8) for f in frames]
    top = header([header_path, decision_path], fp.W)
    q = Image.fromarray(top).quantize(SHOT_COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    top = np.asarray(q.convert("RGB"))
    return fp.save_gif([np.concatenate([top, f]) for f in frames], dst)


if __name__ == "__main__":
    import ast
    for kv in sys.argv[5:]:                                                     # NAME=VALUE: a renderer setting
        k, v = kv.split("=", 1)                                                 # (fp.NAME: fig1c_movie_post's)
        mod, k = (fp, k[3:]) if k.startswith("fp.") else (ps, k)
        assert hasattr(mod, k), k
        setattr(mod, k, ast.literal_eval(v))
    main(*sys.argv[1:5])
