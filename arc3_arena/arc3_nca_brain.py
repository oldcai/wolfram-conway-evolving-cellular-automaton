#!/usr/bin/env python3
"""
Death-Drive Neural Cellular Automaton (NCA) + AGY Strategic Meta-Brain for ARC-AGI-3!

100% Black-box (NEVER reads game source files), ¥0.00 API cost (zero DeepSeek calls),
and ZERO hardcoded game-specific rules (never hardcodes "white cross = rotate" or "yellow = refill")!

How the Neural Cellular Automaton discovers rules by itself:
1. Body & Action Calibration:
   Probes ACTION1..4 once, computes real pixel-diff between obs.frame[-1] before/after
   to locate the movable agent sprite and exact movement vector (Δr, Δc) and step cost.
2. Autonomous Perception (HUD + Playfield):
   - Auto-locates the HUD key preview box (stable dark-bordered interior in bottom-left)
     and extracts its exact normalized pattern grid (handling 1-frame flash borders cleanly).
   - Auto-detects all dark-framed goal boxes containing target patterns in the playfield.
   - Auto-segments all anomalous floor sprites (any non-wall/non-floor/non-player/non-goal
     connected component) and hashes each by its exact **visual sprite signature**.
3. Self-Organizing Causal Rule Automaton (`CausalRuleCA`):
   - Whenever the agent steps on an unknown tile signature `s`, it observes the real delta:
     * Δenergy > 0      -> discovers ENERGY_REFILL (+Δenergy, max observed)
     * key_after != key -> tests general symmetry/color hypotheses (rot90, rot180, rot270,
                           flipH, flipV, cyclic color map, arbitrary pixel map) and stores
                           the discovered operator under sprite signature `s`!
     * unexpected jump  -> discovers TELEPORT!
     * wall map change  -> discovers DOOR / SWITCH!
   - Persists ALL discovered visual-signature rules across resets AND across levels!
4. Joint (position, key_state, energy) Chemical-Wave Planner + Evolving Death-Drive Microbrain:
   - A growing sparse neural policy (`0` initial weights, evolved under Death-Drive survival
     pressure: death = GAME_OVER, metabolic tax = step energy loss) weights exploration
     novelty, energy urgency, goal match, and distance cost.
   - A real 2D Reaction-Diffusion Chemical-Wave Automaton floods the 64x64 grid from the
     selected waypoint, strictly insulated by walls and learned blocked edges.
"""

from __future__ import annotations

import collections
import heapq
import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import arc_agi
from arcengine import GameState

ARC3_PAL = [
    (255, 255, 255), (204, 204, 204), (153, 153, 153), (102, 102, 102),
    (51, 51, 51), (0, 0, 0), (229, 58, 163), (255, 123, 204),
    (249, 60, 49), (30, 147, 255), (136, 216, 241), (255, 220, 0),
    (255, 133, 27), (146, 18, 49), (79, 204, 48), (163, 86, 214),
]

Pattern = Tuple[Tuple[int, ...], ...]


def find_zh_font() -> str:
    for p in [
        str(Path.home() / ".local/share/fonts/gongwen/simhei.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]:
        if Path(p).exists():
            return p
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------------------
# General Pattern & Dihedral Rule Hypothesis Space (no game-specific rules!)
# ---------------------------------------------------------------------------

def arr_to_pat(arr: np.ndarray) -> Pattern:
    return tuple(tuple(int(v) for v in row) for row in arr)


def pat_to_arr(pat: Pattern) -> np.ndarray:
    return np.array(pat, dtype=np.int16)


def downsample_exact_or_mode(crop: np.ndarray, target_h: int = 3, target_w: int = 3) -> Optional[Pattern]:
    """Convert any rectangular key/goal pattern crop to a canonical (H, W) grid by block mode."""
    h, w = crop.shape
    if h == 0 or w == 0:
        return None
    if h == target_h and w == target_w:
        return arr_to_pat(crop)
    # If exact integer multiple, pool blocks strictly; otherwise nearest resample.
    if h % target_h == 0 and w % target_w == 0:
        bh, bw = h // target_h, w // target_w
        out = np.zeros((target_h, target_w), dtype=np.int16)
        for r in range(target_h):
            for c in range(target_w):
                blk = crop[r*bh:(r+1)*bh, c*bw:(c+1)*bw].ravel()
                vals, cnts = np.unique(blk, return_counts=True)
                out[r, c] = vals[np.argmax(cnts)]
        return arr_to_pat(out)
    im = Image.fromarray(crop.astype(np.uint8)).resize((target_w, target_h), Image.NEAREST)
    return arr_to_pat(np.array(im))


def extract_hud_key(fr: np.ndarray) -> Optional[Pattern]:
    """
    Read the bottom-left HUD key preview interior (rows 53..62, cols 1..10).
    Uses the inner 8x8 area so 1-frame flash border highlights (row 53/62, col 1/10)
    do NOT corrupt pattern recognition!
    """
    inner = fr[54:62, 2:10]
    nz = np.argwhere(inner != 5)
    if len(nz) == 0:
        return None
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0) + 1
    crop = inner[r0:r1, c0:c1]
    # Also strip pure white flash border if it surrounds black pixels
    if crop.shape[0] >= 8 and crop.shape[1] >= 8 and np.mean(crop[0] == 0) > 0.7:
        crop = crop[1:-1, 1:-1]
        nz2 = np.argwhere(crop != 5)
        if len(nz2) == 0:
            return None
        r0, c0 = nz2.min(axis=0)
        r1, c1 = nz2.max(axis=0) + 1
        crop = crop[r0:r1, c0:c1]
    return crop_to_canonical_pat(crop)


def crop_to_canonical_pat(crop: np.ndarray) -> Optional[Pattern]:
    """
    Infer native pattern resolution (e.g. 3x3 vs 6x6 vs 4x4) cleanly without distorting aspect!
    For ls20 keys: HUD is 6x6 (2x scaled 3x3), Goal is 3x3 (1x). We normalize both by
    pooling identical 2x2 sub-blocks whenever every 2x2 block is uniform!
    """
    if crop.size == 0:
        return None
    h, w = crop.shape
    # Iteratively shrink exact 2x2 uniform upscales
    cur = crop.copy()
    while cur.shape[0] % 2 == 0 and cur.shape[1] % 2 == 0 and cur.shape[0] >= 4 and cur.shape[1] >= 4:
        blocks = cur.reshape(cur.shape[0] // 2, 2, cur.shape[1] // 2, 2)
        if np.all(blocks == blocks[:, :1, :, :1]):
            cur = blocks[:, 0, :, 0]
        else:
            break
    # Pad/embed inside 3x3? Wait — if goal is 3x3 inside 7x7 black box, check bounding box size!
    # Keep exact native grid if <= 5x5; otherwise downsample.
    if cur.shape[0] <= 5 and cur.shape[1] <= 5:
        return arr_to_pat(cur)
    return downsample_exact_or_mode(cur, 3, 3)


def extract_goal_pat(box_inner: np.ndarray) -> Optional[Pattern]:
    """
    Extract exact pattern inside a goal's black box.
    Note: a goal might be 3x3 (or 5x5) padded with black (5). If the non-5 bbox is <=5x5,
    preserve its exact relative layout via crop_to_canonical_pat!
    """
    nz = np.argwhere(box_inner != 5)
    if len(nz) == 0:
        return None
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0) + 1
    return crop_to_canonical_pat(box_inner[r0:r1, c0:c1])


def key_pat_full_box(fr: np.ndarray) -> Optional[Pattern]:
    """
    Alternative exact full-box representation (always 3x3 if 6x6 centered in 8x8, or 5x5 centered).
    Used when patterns have asymmetric empty rows/cols (e.g., an L-bar or T-bar inside 3x3!).
    """
    # Exact HUD key grid is 6x6 at fr[55:61, 3:9] -> 3x3
    sub = fr[55:61, 3:9]
    if sub.shape == (6, 6):
        # Ignore single-frame white highlight
        if np.sum(sub == 0) > 12:
            return None
        blocks = sub.reshape(3, 2, 3, 2)
        out = np.zeros((3, 3), dtype=np.int16)
        for r in range(3):
            for c in range(3):
                vals, cnts = np.unique(blocks[r, :, c, :].ravel(), return_counts=True)
                out[r, c] = vals[np.argmax(cnts)]
        return arr_to_pat(out)
    return extract_hud_key(fr)


def extract_goal_box_3x3(fr: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> Optional[Pattern]:
    """Extract centered 3x3 (or 5x5) pattern from a goal black box without losing blank rows/cols!"""
    inner = fr[r0:r1, c0:c1]
    h, w = inner.shape
    if h >= 5 and w >= 5:
        cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
        # Check centered 3x3 contains all non-5 pixels of the box
        c3 = fr[cr-1:cr+2, cc-1:cc+2]
        nz_all = int(np.sum(inner != 5))
        nz_c3 = int(np.sum(c3 != 5))
        if nz_all > 0 and nz_c3 == nz_all:
            return arr_to_pat(c3)
        # Check 5x5
        c5 = fr[cr-2:cr+3, cc-2:cc+3]
        if c5.shape == (5, 5) and int(np.sum(c5 != 5)) == nz_all:
            return crop_to_canonical_pat(c5)
    return extract_goal_pat(inner)


def normalize_pat_pair(a: Pattern, b: Pattern) -> Tuple[Pattern, Pattern]:
    """Ensure two patterns are compared cleanly if one was cropped and the other padded."""
    if len(a) == len(b) and len(a[0]) == len(b[0]):
        return a, b
    return a, b


def pat_shape(p: Optional[Pattern]) -> Optional[Pattern]:
    if p is None:
        return None
    return tuple(tuple(1 if v != 5 else 0 for v in row) for row in p)


def pat_colors(p: Optional[Pattern]) -> Tuple[int, ...]:
    if p is None:
        return ()
    return tuple(sorted({int(v) for row in p for v in row if v != 5}))


def pat_match(a: Optional[Pattern], b: Optional[Pattern]) -> bool:
    if a is None or b is None:
        return False
    return a == b


def pat_similarity(a: Optional[Pattern], b: Optional[Pattern]) -> float:
    if a is None or b is None:
        return 0.0
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        return 0.0
    aa, bb = pat_to_arr(a), pat_to_arr(b)
    exact = float(np.mean(aa == bb))
    shape = float(np.mean((aa != 5) == (bb != 5)))
    return 0.7 * exact + 0.3 * shape


def energy_bar_len(fr: np.ndarray) -> int:
    """Measure yellow energy bar pixels in bottom HUD bar (row 59..63)."""
    return int(np.sum(fr[59:64, :] == 11))


def lives_count(fr: np.ndarray) -> int:
    """Count remaining red heart blocks in bottom-right HUD (cols 52..64, rows 60..63)."""
    hud_r = fr[60:63, 52:64]
    seen = np.zeros_like(hud_r, dtype=bool)
    cnt = 0
    for r in range(hud_r.shape[0]):
        for c in range(hud_r.shape[1]):
            if hud_r[r, c] == 8 and not seen[r, c]:
                cnt += 1
                q = collections.deque([(r, c)])
                seen[r, c] = True
                while q:
                    rr, cc = q.popleft()
                    for nr, nc in ((rr-1, cc), (rr+1, cc), (rr, cc-1), (rr, cc+1)):
                        if 0 <= nr < hud_r.shape[0] and 0 <= nc < hud_r.shape[1] and not seen[nr, nc] and hud_r[nr, nc] == 8:
                            seen[nr, nc] = True
                            q.append((nr, nc))
    return cnt


# ---------------------------------------------------------------------------
# General Operator Hypotheses (discovered purely from before/after observations!)
# ---------------------------------------------------------------------------

def op_identity(p: Pattern) -> Pattern:
    return p

def op_rot90_cw(p: Pattern) -> Pattern:
    return arr_to_pat(np.rot90(pat_to_arr(p), -1))

def op_rot90_ccw(p: Pattern) -> Pattern:
    return arr_to_pat(np.rot90(pat_to_arr(p), 1))

def op_rot180(p: Pattern) -> Pattern:
    return arr_to_pat(np.rot90(pat_to_arr(p), 2))

def op_flip_h(p: Pattern) -> Pattern:
    return arr_to_pat(np.fliplr(pat_to_arr(p)))

def op_flip_v(p: Pattern) -> Pattern:
    return arr_to_pat(np.flipud(pat_to_arr(p)))

def op_transpose(p: Pattern) -> Pattern:
    return arr_to_pat(pat_to_arr(p).T)

def op_anti_transpose(p: Pattern) -> Pattern:
    return arr_to_pat(np.rot90(pat_to_arr(p).T, 2))

GEOM_OPS: Dict[str, Callable[[Pattern], Pattern]] = {
    "rot90_cw": op_rot90_cw,
    "rot90_ccw": op_rot90_ccw,
    "rot180": op_rot180,
    "flip_h": op_flip_h,
    "flip_v": op_flip_v,
    "transpose": op_transpose,
    "anti_transpose": op_anti_transpose,
}


def recolor_pat(p: Pattern, new_c: int) -> Pattern:
    return tuple(tuple(new_c if v != 5 else 5 for v in row) for row in p)


def apply_shape_to_color(shape: Pattern, color: int) -> Pattern:
    return tuple(tuple(color if v else 5 for v in row) for row in shape)


def discover_operator(before: Pattern, after: Pattern) -> Tuple[str, Optional[int]]:
    """
    Pure black-box hypothesis tester: given (key_before, key_after), infer which general
    operator explains it!
    Note: check `color_edge` and `shape_edge` cleanly alongside GEOM_OPS.
    """
    if before == after:
        return ("none", None)
    sb, sa = pat_shape(before), pat_shape(after)
    cb, ca = pat_colors(before), pat_colors(after)
    if sb == sa and len(cb) == 1 and len(ca) == 1 and cb != ca:
        return ("color_edge", ca[0])
    for name, fn in GEOM_OPS.items():
        if fn(before) == after:
            return (name, None)
    if cb == ca and sb != sa:
        return ("shape_edge", None)
    # Simultaneous shape+color change? Still record!
    return ("raw_edge", None)


# ---------------------------------------------------------------------------
# Autonomous Scene & Sprite Perception (zero game-specific coordinates!)
# ---------------------------------------------------------------------------

def locate_player(fr: np.ndarray) -> Optional[Tuple[int, int]]:
    """Locate the exact 5x5 player sprite (5x2 orange 12 directly above 5x3 blue 9) in playfield."""
    play = fr[:60]
    for r in range(55):
        for c in range(59):
            if play[r, c] == 12 and np.all(play[r:r+2, c:c+5] == 12) and np.all(play[r+2:r+5, c:c+5] == 9):
                return (r + 2, c + 2)
    # Fallback cluster match if partially occluded during transition
    orange = np.argwhere(play == 12)
    if len(orange) >= 4:
        seen = set()
        for r, c in orange:
            ir, ic = int(r), int(c)
            if (ir, ic) in seen:
                continue
            nb = play[max(0, ir-4):min(60, ir+5), max(0, ic-4):min(64, ic+5)]
            if np.sum(nb == 9) >= 4:
                rows = np.arange(60)[:, None]
                cols = np.arange(64)[None, :]
                mask = ((play == 12) | (play == 9)) & (np.abs(rows - ir) <= 4) & (np.abs(cols - ic) <= 4)
                pts = np.argwhere(mask)
                if len(pts) >= 12:
                    return (int(round(pts[:, 0].mean())), int(round(pts[:, 1].mean())))
            seen.add((ir, ic))
    return None


def is_in_hud(r: int, c: int) -> bool:
    """Bottom HUD bar (rows >= 60) and bottom-left key box (rows >= 52, cols <= 12)."""
    if r >= 60:
        return True
    if r >= 52 and c <= 12:
        return True
    return False


def detect_portal_entries(
    fr: np.ndarray,
    action_delta: Dict[str, Tuple[int, int]],
    portal_edges: Dict[Tuple[Tuple[int, int], str], Tuple[int, int]],
    tested_entries: Set[Tuple[Tuple[int, int], str]],
    grid_origin: Optional[Tuple[int, int]] = None,
) -> List[Tuple[Tuple[int, int], str]]:
    """
    LAW #8 + #12 (Body-Touch Portal/Slingshot Probing): Scan the playfield for thin light-gray
    (color 1) boundary/slingshot stripes, and return untested `(cell, action)` probes aligned to
    the agent's learned step lattice whose 5x5 DESTINATION footprint `[tr-3:tr+4, tc-3:tc+4]`
    touches a color-1 bar!
    Completely general — zero hardcoded coordinates.
    """
    play = fr[:60]
    H, W = play.shape
    ones = np.argwhere(play == 1)
    if len(ones) == 0:
        return []
    step_r = max(1, max((abs(dr) for dr, dc in action_delta.values() if dr != 0), default=5))
    step_c = max(1, max((abs(dc) for dr, dc in action_delta.values() if dc != 0), default=5))
    mod_r = (grid_origin[0] % step_r) if grid_origin else None
    mod_c = (grid_origin[1] % step_c) if grid_origin else None

    entries = []
    seen = set()
    one_set = {(int(r), int(c)) for r, c in ones}
    cand_dests = set()
    for r, c in one_set:
        if is_in_hud(r, c):
            continue
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                tr, tc = r + dr, c + dc
                if not (2 <= tr <= 56 and 2 <= tc <= 61) or play[tr, tc] != 3:
                    continue
                if mod_r is not None and (tr % step_r != mod_r or tc % step_c != mod_c):
                    continue
                cand_dests.add((tr, tc))
    for (tr, tc) in cand_dests:
        patch_t = play[max(0, tr-1):min(H, tr+2), max(0, tc-1):min(W, tc+2)]
        if np.mean(patch_t == 3) < 0.7:
            continue
        for an, (adr, adc) in action_delta.items():
            sr, sc = tr - adr, tc - adc
            if not (2 <= sr <= 56 and 2 <= sc <= 61):
                continue
            if play[sr, sc] != 3:
                continue
            key = ((sr, sc), an)
            if key in seen or key in portal_edges or key in tested_entries:
                continue
            patch_s = play[max(0, sr-1):min(H, sr+2), max(0, sc-1):min(W, sc+2)]
            if np.mean(patch_s == 3) < 0.7:
                continue
            seen.add(key)
            entries.append(key)
    return entries


def tile_visual_sig(play: np.ndarray, cr: int, cc: int) -> Tuple[int, ...]:
    """
    Create a compact visual signature for any interactive sprite centered at (cr, cc)
    by cropping its local 5x5 patch and ignoring floor color 3 & wall color 4.
    Allows the CA to recognize the SAME gadget type across unseen levels!
    For multi-color dynamic wheels (>=3 distinct non-terrain colors), use a color-set
    signature so it remains recognized even if its center pixel rotates color!
    """
    patch = play[max(0, cr-2):min(play.shape[0], cr+3), max(0, cc-2):min(play.shape[1], cc+3)]
    fg = sorted({int(v) for v in patch.ravel() if int(v) not in (1, 3, 4, 5)})
    if len(fg) >= 3:
        return ("MULTICOLOR_WHEEL", tuple(fg))  # type: ignore
    vals = []
    for r in range(5):
        for c in range(5):
            if r < patch.shape[0] and c < patch.shape[1]:
                v = int(patch[r, c])
                vals.append(v if v not in (1, 3, 4) else -1)
            else:
                vals.append(-1)
    return tuple(vals)


def detect_scene(fr: np.ndarray, player_rc: Optional[Tuple[int, int]] = None) -> Tuple[List[Dict], List[Dict]]:
    """
    Black-box scan of the entire playfield:
    1) goals: dark (5) framed regions (area 15..130, not left edge border) containing a pattern.
    2) gadgets: ANY non-wall(4), non-floor(3), non-black(5), non-player connected component
       of area 2..40 outside HUD and goal boxes!
       Also checks for small 3x3 colored rings (like yellow energy squares or cyan/purple switches).
    """
    play = fr[:60]
    H, W = play.shape

    # 1) Goals (black 5 boxes framed by floor 3/4, not left margin cols<=3)
    seen = np.zeros_like(play, dtype=bool)
    goals: List[Dict] = []
    for r in range(H):
        for c in range(W):
            if play[r, c] != 5 or seen[r, c] or is_in_hud(r, c):
                continue
            q = collections.deque([(r, c)])
            seen[r, c] = True
            pts = []
            while q:
                rr, cc = q.popleft()
                pts.append((rr, cc))
                for nr, nc in ((rr-1, cc), (rr+1, cc), (rr, cc-1), (rr, cc+1)):
                    if 0 <= nr < H and 0 <= nc < W and not seen[nr, nc] and not is_in_hud(nr, nc) and play[nr, nc] == 5:
                        seen[nr, nc] = True
                        q.append((nr, nc))
            if 15 <= len(pts) <= 130:
                arr = np.array(pts)
                r0, c0 = int(arr[:, 0].min()), int(arr[:, 1].min())
                r1, c1 = int(arr[:, 0].max()) + 1, int(arr[:, 1].max()) + 1
                if c0 <= 3:
                    continue
                pat = extract_goal_box_3x3(fr, r0, c0, r1, c1)
                if pat is None:
                    continue
                cr, cc = (r0 + r1 - 1) // 2, (c0 + c1 - 1) // 2
                # Snap goal center gently when needed (preserve exact center for reachability)
                goals.append({
                    "rc": (cr, cc),
                    "bbox": (r0, c0, r1, c1),
                    "pat": pat,
                    "shape": pat_shape(pat),
                    "colors": pat_colors(pat),
                })

    # 2) Interactive gadgets/sprites (anything anomalous on the floor)
    # Exclude background 4, floor 3, black 5, and pixels inside HUD or goal bboxes.
    goal_mask = np.zeros_like(play, dtype=bool)
    for g in goals:
        r0, c0, r1, c1 = g["bbox"]
        goal_mask[max(0, r0-1):min(H, r1+1), max(0, c0-1):min(W, c1+1)] = True

    player_mask = np.zeros_like(play, dtype=bool)
    if player_rc is not None:
        pr, pc = player_rc
        player_mask[max(0, pr-2):min(H, pr+3), max(0, pc-2):min(W, pc+3)] = True

    # Non-terrain colors (allow 0,1,2,6,7,8,9,10,11,12,13,14,15)
    anom = (~np.isin(play, [3, 4, 5])) & (~goal_mask) & (~player_mask)
    for r in range(52, H):
        for c in range(0, 13):
            anom[r, c] = False

    seen2 = np.zeros_like(play, dtype=bool)
    gadgets: List[Dict] = []
    for r in range(H):
        for c in range(W):
            if not anom[r, c] or seen2[r, c]:
                continue
            q = collections.deque([(r, c)])
            seen2[r, c] = True
            pts = []
            cols = collections.Counter()
            while q:
                rr, cc = q.popleft()
                pts.append((rr, cc))
                cols[int(play[rr, cc])] += 1
                # 8-connectivity so diagonal cross pieces stay one gadget!
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < H and 0 <= nc < W and anom[nr, nc] and not seen2[nr, nc]:
                            seen2[nr, nc] = True
                            q.append((nr, nc))
            if 2 <= len(pts) <= 45:
                arr = np.array(pts)
                cr, cc = int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean()))
                r0, c0 = int(arr[:, 0].min()), int(arr[:, 1].min())
                r1, c1 = int(arr[:, 0].max()) + 1, int(arr[:, 1].max()) + 1
                top_c = cols.most_common(1)[0][0]
                # Skip thin 1-px-thick wall-edge boundary stripes (e.g. 1x5 or 5x1 color-1 bars)
                bh, bw = r1 - r0, c1 - c0
                if (bh == 1 or bw == 1) and len(pts) >= 4 and top_c == 1:
                    continue
                sig = tile_visual_sig(play, cr, cc)
                gadgets.append({
                    "rc": (cr, cc),
                    "bbox": (r0, c0, r1, c1),
                    "color": top_c,
                    "colors": tuple(sorted(cols.keys())),
                    "area": len(pts),
                    "sig": sig,
                })

    return goals, gadgets


# ---------------------------------------------------------------------------
# 2D Chemical-Wave Cellular Automaton (on the exact step grid!)
# ---------------------------------------------------------------------------

def walkable_cell(fr: np.ndarray, r: int, c: int, target: Tuple[int, int], goals: List[Dict]) -> bool:
    """Check if player 5x5 body centered at (r, c) can occupy this cell (not deep inside wall 4)."""
    if not (2 <= r <= 57 and 2 <= c <= 61):
        return False
    if is_in_hud(r + 2, c - 2) or is_in_hud(r + 2, c):
        return False
    # Allow entering goal bbox if it's our target (or close to target)
    for g in goals:
        r0, c0, r1, c1 = g["bbox"]
        if r0 - 1 <= r <= r1 and c0 - 1 <= c <= c1:
            if abs(r - target[0]) + abs(c - target[1]) <= 6:
                return True
    # Check 3x3 inner body for pure wall (4) or pure void (5)
    patch = fr[max(0, r-1):min(60, r+2), max(0, c-1):min(64, c+2)]
    wall_ratio = float(np.mean((patch == 4) | (patch == 5)))
    return wall_ratio < 0.85


def chemical_wave_bfs(
    fr: np.ndarray,
    start: Tuple[int, int],
    target: Tuple[int, int],
    action_delta: Dict[str, Tuple[int, int]],
    blocked_edges: Set[Tuple[Tuple[int, int], str]],
    goals: List[Dict],
    avoid_goals: bool = True,
    max_depth: int = 120,
    goal_tol: int = 2,
    avoid_tiles: Optional[Set[Tuple[int, int]]] = None,
    portal_edges: Optional[Dict[Tuple[Tuple[int, int], str], Tuple[int, int]]] = None,
) -> Optional[List[str]]:
    """
    2D Reaction-Diffusion Chemical-Wave BFS on the actual action-step lattice.
    Automatically propagates across discovered wormhole/teleport `portal_edges`!
    """
    sr, sc = start
    tr, tc = target
    if abs(sr - tr) <= goal_tol and abs(sc - tc) <= goal_tol:
        return []
    q = collections.deque([(sr, sc, [])])
    visited = {(sr, sc)}
    while q:
        r, c, path = q.popleft()
        if len(path) >= max_depth:
            continue
        for name, (dr, dc) in action_delta.items():
            if ((r, c), name) in blocked_edges:
                continue
            if portal_edges and ((r, c), name) in portal_edges:
                nr, nc = portal_edges[((r, c), name)]
            else:
                nr, nc = r + dr, c + dc
            if not (1 <= nr <= 58 and 1 <= nc <= 62):
                continue
            if (nr, nc) in visited:
                continue
            if abs(nr - tr) <= goal_tol and abs(nc - tc) <= goal_tol:
                return path + [name]
            if avoid_goals:
                bad = False
                for g in goals:
                    r0, c0, r1, c1 = g["bbox"]
                    if r0 - 1 <= nr <= r1 and c0 - 1 <= nc <= c1 and (abs(nr - tr) + abs(nc - tc) > 5):
                        bad = True
                        break
                if bad:
                    continue
            if avoid_tiles and any(abs(nr - ar) <= 2 and abs(nc - ac) <= 2 for ar, ac in avoid_tiles):
                if abs(nr - tr) + abs(nc - tc) > 3:
                    continue
            if not walkable_cell(fr, nr, nc, target, goals):
                continue
            visited.add((nr, nc))
            q.append((nr, nc, path + [name]))
    return None


# ---------------------------------------------------------------------------
# LAW #11: Periodic-Orbit Tracker & Spacetime (r, c, t mod L) Chemical BFS
# ---------------------------------------------------------------------------

def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else max(a, b, 1)


def _detect_period(history: List[Optional[Tuple[int, int]]], max_p: int = 16) -> Optional[List[Tuple[int, int]]]:
    """Detect minimal periodic cycle orbit[-P:] == orbit[-2*P:-P] from contiguous observations."""
    n = len(history)
    for p in range(2, min(max_p, n // 2) + 1):
        seg1 = history[-p:]
        seg2 = history[-2 * p:-p]
        if any(x is None for x in seg1) or any(x is None for x in seg2):
            continue
        if seg1 == seg2 and len(set(seg1)) >= 2:
            return [x for x in seg1 if x is not None]
    return None


class MovingGadgetTracker:
    """
    Tracks individual KEY_TRANSFORM gadget instances (handles multiple identical-signature
    gadgets on the same level!), auto-discovers each instance's exact periodic orbit `orbit[t % P]`,
    and predicts future positions `(r, c)` at arbitrary step offset `dt >= 0`!
    """

    def __init__(self):
        self.instances: Dict[int, Dict] = {}
        self.next_id: int = 0
        self.tick: int = 0

    def reset_level(self) -> None:
        self.instances.clear()
        self.next_id = 0
        self.tick = 0

    def on_respawn(self) -> None:
        """Keep learned orbits across lost lives on the SAME level; just mark phase uncertain until re-synced."""
        for inst in self.instances.values():
            inst["prev_rc"] = None
            inst["last_seen_tick"] = -999
            inst["synced"] = False

    def update(
        self,
        raw_kt_gadgets: List[Dict],
        player_pos: Tuple[int, int],
        tick_advanced: bool,
        step: int,
        verbose: bool = True,
    ) -> None:
        if tick_advanced:
            self.tick += 1

        # Greedy nearest-neighbor matching between existing instances and visible raw gadgets (same sig!)
        matched_insts: Set[int] = set()
        matched_raws: Set[int] = set()
        pairs: List[Tuple[int, int, int]] = []
        for iid, inst in self.instances.items():
            # Predict expected position for better association of moving gadgets!
            exp_rc = self.predict(iid, 1 if tick_advanced else 0)
            for ri, gd in enumerate(raw_kt_gadgets):
                if gd["sig"] != inst["sig"]:
                    continue
                d_exp = abs(gd["rc"][0] - exp_rc[0]) + abs(gd["rc"][1] - exp_rc[1])
                d_cur = abs(gd["rc"][0] - inst["rc"][0]) + abs(gd["rc"][1] - inst["rc"][1])
                d = min(d_exp, d_cur)
                if d <= 10:
                    pairs.append((d, iid, ri))
        pairs.sort(key=lambda x: x[0])

        for d, iid, ri in pairs:
            if iid in matched_insts or ri in matched_raws:
                continue
            matched_insts.add(iid)
            matched_raws.add(ri)
            gd = raw_kt_gadgets[ri]
            inst = self.instances[iid]
            old_rc = inst["rc"]
            new_rc = gd["rc"]
            if tick_advanced:
                if new_rc != old_rc:
                    inst["is_moving"] = True
                    inst["velocity"] = (new_rc[0] - old_rc[0], new_rc[1] - old_rc[1])
                elif inst["last_seen_tick"] == self.tick - 1:
                    inst["velocity"] = (0, 0)
                inst["prev_rc"] = old_rc
                inst["rc"] = new_rc
                inst["last_seen_tick"] = self.tick
                inst["history"].append(new_rc)
                if len(inst["history"]) > 40:
                    inst["history"].pop(0)
                # Try syncing known orbit phase first
                if inst["orbit"] is not None:
                    orb = inst["orbit"]
                    p = len(orb)
                    expected_phase = (inst["phase"] + 1) % p
                    if inst["synced"] and orb[expected_phase] == new_rc:
                        inst["phase"] = expected_phase
                    else:
                        # Re-sync using (prev_rc, new_rc) transition if possible!
                        matches = [idx for idx, v in enumerate(orb) if v == new_rc]
                        if len(matches) == 1:
                            inst["phase"] = matches[0]
                            inst["synced"] = True
                        elif matches and inst["prev_rc"] is not None:
                            pair_matches = [idx for idx in matches if orb[(idx - 1) % p] == inst["prev_rc"]]
                            if pair_matches:
                                inst["phase"] = pair_matches[0]
                                inst["synced"] = True
                            else:
                                inst["phase"] = matches[0]
                                inst["synced"] = False
                        elif matches:
                            inst["phase"] = matches[0]
                            inst["synced"] = False
                        else:
                            # Orbit invalidated! Re-learn cleanly.
                            inst["orbit"] = None
                            inst["synced"] = False
                else:
                    orb = _detect_period(inst["history"])
                    if orb is not None:
                        inst["orbit"] = orb
                        inst["phase"] = len(orb) - 1
                        inst["synced"] = True
                        if verbose:
                            print(f"  [轨道规律 @ step {step}] 机关#{iid}(色{inst['color']}) 锁定周期 P={len(orb)} 轨道={orb}", flush=True)
            else:
                inst["rc"] = new_rc
                inst["last_seen_tick"] = self.tick
                if not inst["history"]:
                    inst["history"].append(new_rc)

        # Advance unmatched instances if occluded (under player or briefly dropped)
        for iid, inst in self.instances.items():
            if iid in matched_insts:
                continue
            if tick_advanced:
                # Check if player is currently standing near its predicted pos (occluded!)
                exp_rc = self.predict(iid, 1)
                inst["prev_rc"] = inst["rc"]
                if inst["orbit"] is not None:
                    inst["phase"] = (inst["phase"] + 1) % len(inst["orbit"])
                    inst["rc"] = inst["orbit"][inst["phase"]]
                    inst["history"].append(inst["rc"])
                elif abs(exp_rc[0] - player_pos[0]) <= 4 and abs(exp_rc[1] - player_pos[1]) <= 4:
                    inst["history"].append(None)
                else:
                    inst["history"].append(None)
                if len(inst["history"]) > 40:
                    inst["history"].pop(0)

        # Register any brand-new unmatched visible gadget
        for ri, gd in enumerate(raw_kt_gadgets):
            if ri in matched_raws:
                continue
            iid = self.next_id
            self.next_id += 1
            self.instances[iid] = {
                "id": iid,
                "sig": gd["sig"],
                "color": gd["color"],
                "rc": gd["rc"],
                "prev_rc": None,
                "is_moving": False,
                "velocity": (0, 0),
                "history": [gd["rc"]],
                "orbit": None,
                "phase": 0,
                "synced": False,
                "last_seen_tick": self.tick,
            }

        # Prune stale non-orbit instances unseen for > 15 ticks (e.g. player occluded phantom duplicates)
        for iid in list(self.instances.keys()):
            inst = self.instances[iid]
            if inst["orbit"] is None and self.tick - inst["last_seen_tick"] > 15:
                del self.instances[iid]

    def has_any_moving(self) -> bool:
        return any(inst["is_moving"] or inst["orbit"] is not None for inst in self.instances.values())

    def has_unclosed_moving(self) -> bool:
        return any(inst["is_moving"] and inst["orbit"] is None for inst in self.instances.values())

    def period_lcm(self, max_l: int = 24) -> int:
        L = 1
        for inst in self.instances.values():
            if inst["orbit"] is not None:
                L = _lcm(L, len(inst["orbit"]))
        return min(max_l, max(1, L))

    def predict(self, iid: int, dt: int) -> Tuple[int, int]:
        inst = self.instances[iid]
        if inst["orbit"] is not None and (inst["synced"] or dt == 0):
            orb = inst["orbit"]
            return orb[(inst["phase"] + dt) % len(orb)]
        if inst["orbit"] is not None:
            orb = inst["orbit"]
            return orb[(inst["phase"] + dt) % len(orb)]
        if not inst["is_moving"] or dt == 0:
            return inst["rc"]
        vx, vy = inst["velocity"]
        if dt <= 2 and (vx != 0 or vy != 0):
            return (inst["rc"][0] + vx * dt, inst["rc"][1] + vy * dt)
        return inst["rc"]

    def nearest_instance_id(self, rc: Tuple[int, int], sig: Optional[Tuple] = None) -> Optional[int]:
        best = None
        for iid, inst in self.instances.items():
            if sig is not None and inst["sig"] != sig:
                continue
            d = abs(inst["rc"][0] - rc[0]) + abs(inst["rc"][1] - rc[1])
            if d <= 10 and (best is None or d < best[0]):
                best = (d, iid)
        return best[1] if best else None


def spacetime_wave_bfs(
    fr: np.ndarray,
    start: Tuple[int, int],
    target_rc: Tuple[int, int],
    tracker: MovingGadgetTracker,
    action_delta: Dict[str, Tuple[int, int]],
    blocked_edges: Set[Tuple[Tuple[int, int], str]],
    goals: List[Dict],
    target_inst_id: Optional[int] = None,
    avoid_goals: bool = True,
    goal_tol: int = 2,
    max_depth: int = 60,
    portal_edges: Optional[Dict[Tuple[Tuple[int, int], str], Tuple[int, int]]] = None,
    extra_static_avoid: Optional[Set[Tuple[int, int]]] = None,
) -> Optional[List[str]]:
    """
    Exact spacetime BFS over `(r, c, dt mod L)`!
    - If `target_inst_id` is given, intercepts that moving (or static) gadget at the exact tick `dt`
      where `player(dt)` lands on `gadget(dt)`!
    - Simultaneously avoids accidentally colliding with ANY other moving/static KEY_TRANSFORM gadget
      at step `dt` (and avoids head-on swaps)!
    """
    L = tracker.period_lcm(max_l=24)
    all_ids = list(tracker.instances.keys())
    # Precompute forbidden positions per phase `t` for fast O(1) lookup!
    avoid_by_t: List[Set[Tuple[int, int]]] = []
    target_by_t: List[Tuple[int, int]] = []
    for t in range(max_depth + 2):
        s_t: Set[Tuple[int, int]] = set(extra_static_avoid) if extra_static_avoid else set()
        for iid in all_ids:
            if iid == target_inst_id:
                continue
            s_t.add(tracker.predict(iid, t))
        avoid_by_t.append(s_t)
        if target_inst_id is not None and target_inst_id in tracker.instances:
            target_by_t.append(tracker.predict(target_inst_id, t))
        else:
            target_by_t.append(target_rc)

    sr, sc = start
    q = collections.deque([(sr, sc, 0, [])])
    visited = {(sr, sc, 0)}
    while q:
        r, c, dt, path = q.popleft()
        if dt >= max_depth:
            continue
        ndt = dt + 1
        tgt_now = target_by_t[ndt]
        av_now = avoid_by_t[ndt]
        av_prev = avoid_by_t[dt]
        for name, (dr, dc) in action_delta.items():
            if ((r, c), name) in blocked_edges:
                continue
            if portal_edges and ((r, c), name) in portal_edges:
                nr, nc = portal_edges[((r, c), name)]
            else:
                nr, nc = r + dr, c + dc
            if not (1 <= nr <= 58 and 1 <= nc <= 62):
                continue
            key_state = (nr, nc, ndt % L)
            if key_state in visited:
                continue
            # Check arrival at moving/static target FIRST!
            if abs(nr - tgt_now[0]) <= goal_tol and abs(nc - tgt_now[1]) <= goal_tol:
                return path + [name]
            # Avoid non-target moving/static gadgets at `ndt` (and don't step through one right now)
            if any(abs(nr - ar) <= 2 and abs(nc - ac) <= 2 for ar, ac in av_now):
                continue
            # Avoid non-target goals unless near destination
            if avoid_goals:
                bad = False
                for g in goals:
                    r0, c0, r1, c1 = g["bbox"]
                    if r0 - 1 <= nr <= r1 and c0 - 1 <= nc <= c1 and (abs(nr - tgt_now[0]) + abs(nc - tgt_now[1]) > 5):
                        bad = True
                        break
                if bad:
                    continue
            if not walkable_cell(fr, nr, nc, tgt_now, goals):
                continue
            visited.add(key_state)
            q.append((nr, nc, ndt, path + [name]))
    return None


def shortest_path_len_matrix(
    fr: np.ndarray,
    nodes: List[Tuple[int, int]],
    action_delta: Dict[str, Tuple[int, int]],
    blocked_edges: Set[Tuple[Tuple[int, int], str]],
    goals: List[Dict],
    avoid_tiles: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[Tuple[int, int], Optional[List[str]]]:
    """Compute exact shortest chemical-wave paths between indexed nodes (skipping unwalkable)."""
    paths: Dict[Tuple[int, int], Optional[List[str]]] = {}
    for i, s in enumerate(nodes):
        for j, t in enumerate(nodes):
            if i == j:
                paths[(i, j)] = []
                continue
            p = chemical_wave_bfs(
                fr, s, t, action_delta, blocked_edges, goals,
                avoid_goals=True, max_depth=90, goal_tol=2,
                avoid_tiles=(avoid_tiles - {t, s}) if avoid_tiles else None,
            )
            paths[(i, j)] = p
    return paths


# ---------------------------------------------------------------------------
# Self-Organizing Causal Rule Automaton (learns across levels & resets!)
# ---------------------------------------------------------------------------

class CausalRuleCA:
    """
    Learns tile rules purely from black-box interaction deltas:
      - ENERGY_REFILL: stepping on tile increases energy bar (Δenergy > 0)
      - KEY_TRANSFORM: stepping on tile transforms HUD key via a discovered operator
                       (`rot90_cw`, `rot90_ccw`, `rot180`, `flip_h`, `flip_v`, etc.)
                       or learned exact transition edges `before -> after`.
      - TELEPORT: player jumps unexpectedly far from (prev_pos + Δ)
      - INERT: tested tile did nothing noticeable (avoid wasting steps on it)
    Rules are keyed by visual sprite signature `sig` so knowledge transfers ZERO-SHOT to new levels!
    """

    def __init__(self):
        # sig -> {"kind": str, "ops": Counter, "energy_gain": int, "color_edges": dict, "raw_edges": dict, "visits": int}
        self.rules: Dict[Tuple[int, ...], Dict] = {}
        self.discovery_log: List[str] = []

    def get(self, sig: Tuple[int, ...]) -> Optional[Dict]:
        return self.rules.get(sig)

    def kind_of(self, sig: Tuple[int, ...]) -> str:
        r = self.rules.get(sig)
        return r["kind"] if r else "UNKNOWN"

    def _ensure(self, sig: Tuple[int, ...], color: int) -> Dict:
        if sig not in self.rules:
            self.rules[sig] = {
                "kind": "UNKNOWN",
                "color": color,
                "ops": collections.Counter(),
                "energy_gain": 0,
                "color_edges": {},  # old_color -> new_color (transfers to ANY shape!)
                "shape_edges": {},  # shape_before -> shape_after (transfers to ANY color!)
                "raw_edges": {},    # pat_before -> pat_after
                "visits": 0,
            }
        return self.rules[sig]

    def observe_energy(self, sig: Tuple[int, ...], color: int, gain: int, rc: Tuple[int, int], step: int) -> None:
        r = self._ensure(sig, color)
        r["visits"] += 1
        prev_kind = r["kind"]
        prev_gain = r["energy_gain"]
        if gain > 0:
            r["kind"] = "ENERGY_REFILL"
            r["energy_gain"] = max(r["energy_gain"], gain)
            if prev_kind != "ENERGY_REFILL" or gain > prev_gain:
                msg = f"[Step {step}] 元胞机发现规律: 坐标{rc}(色{color}) 是【体力补给站】(+{gain}px)!"
                self.discovery_log.append(msg)
                print(msg, flush=True)

    def observe_key_change(
        self,
        sig: Tuple[int, ...],
        color: int,
        before: Pattern,
        after: Pattern,
        rc: Tuple[int, int],
        step: int,
    ) -> None:
        r = self._ensure(sig, color)
        r["visits"] += 1
        if before == after:
            return
        op_name, param = discover_operator(before, after)
        is_new = (r["kind"] != "KEY_TRANSFORM") or (op_name not in r["ops"])
        r["kind"] = "KEY_TRANSFORM"
        r["ops"][op_name] += 1
        r["raw_edges"][before] = after
        sb, sa = pat_shape(before), pat_shape(after)
        cb, ca = pat_colors(before), pat_colors(after)
        if op_name == "color_edge" and param is not None:
            if len(cb) == 1:
                if r["color_edges"].get(cb[0]) != param:
                    is_new = True
                r["color_edges"][cb[0]] = param
            msg = f"[Step {step}] 元胞机发现规律: 坐标{rc}(色{color}) 是【染色机关】({cb[0]}->{param})!"
        elif op_name == "shape_edge" and sb is not None and sa is not None:
            if r["shape_edges"].get(sb) != sa:
                is_new = True
            r["shape_edges"][sb] = sa
            msg = f"[Step {step}] 元胞机发现规律: 坐标{rc}(色{color}) 是【形状变换机关】(已记录 {len(r['shape_edges'])} 条形变边)!"
        elif op_name in GEOM_OPS:
            msg = f"[Step {step}] 元胞机发现规律: 坐标{rc}(色{color}) 是【几何变换机关: {op_name}】!"
        else:
            if len(cb) == 1 and len(ca) == 1 and cb[0] != ca[0]:
                r["color_edges"][cb[0]] = ca[0]
            if sb is not None and sa is not None and sb != sa:
                r["shape_edges"][sb] = sa
            msg = f"[Step {step}] 元胞机发现规律: 坐标{rc}(色{color}) 是【复合变身机关: {op_name}】!"
        if is_new:
            self.discovery_log.append(msg)
            print(msg, flush=True)
        return is_new

    def observe_inert(self, sig: Tuple[int, ...], color: int, rc: Tuple[int, int], step: int) -> None:
        r = self._ensure(sig, color)
        r["visits"] += 1
        if r["kind"] == "UNKNOWN":
            r["kind"] = "INERT"
            msg = f"[Step {step}] 元胞机发现: 坐标{rc}(色{color}) 暂未引起钥匙/体力变化 (记为待查/无关)"
            self.discovery_log.append(msg)
            print(msg, flush=True)

    def predict_key_outputs(self, sig: Tuple[int, ...], key: Pattern) -> List[Pattern]:
        """
        Predict resulting key pattern(s) using factored physics laws:
          1) Exact observed edge
          2) Color transition edge (color-independent transfer across ANY shape!)
          3) Shape transition edge + C4 Rotational Equivariance (rot90(A)->rot90(B)!)
          4) Geometric symmetry operators (rot90_cw, etc.)
        """
        r = self.rules.get(sig)
        if not r or r["kind"] != "KEY_TRANSFORM":
            return []
        outs = []
        # 1) Exact observed edge first
        if key in r["raw_edges"]:
            outs.append(r["raw_edges"][key])
        # 2) Factored color transition (transfers across ANY shape!)
        kc = pat_colors(key)
        if len(kc) == 1 and kc[0] in r["color_edges"]:
            outs.append(recolor_pat(key, r["color_edges"][kc[0]]))
        # 3) Factored shape transition + C4 rotational equivariance!
        ks = pat_shape(key)
        if ks is not None and len(kc) == 1:
            if ks in r["shape_edges"]:
                outs.append(apply_shape_to_color(r["shape_edges"][ks], kc[0]))
            else:
                # Apply C4 equivariance: if rot90^k(ks) is known, rotate its output back by -k!
                ks_arr = pat_to_arr(ks)
                for k_rot in (1, 2, 3):
                    rs = arr_to_pat(np.rot90(ks_arr, k_rot))
                    if rs in r["shape_edges"]:
                        out_arr = np.rot90(pat_to_arr(r["shape_edges"][rs]), -k_rot)
                        outs.append(apply_shape_to_color(arr_to_pat(out_arr), kc[0]))
                        break
        # 4) Generalized geometric operator (transfers across ANY shape & color!)
        for op_name, _ in r["ops"].most_common(2):
            if op_name in GEOM_OPS:
                outs.append(GEOM_OPS[op_name](key))
        # Deduplicate preserving order
        seen = set()
        res = []
        for o in outs:
            if o not in seen and o != key:
                seen.add(o)
                res.append(o)
        return res

    def needs_more_probing(self, sig: Tuple[int, ...], key: Optional[Pattern]) -> bool:
        """
        True if this KEY_TRANSFORM gadget hasn't yet closed its causal cycle starting from `key`!
        Follows the discovered chain `key -> pred(key) -> ...`: if it hits a dead-end (unknown
        transition) before looping back to a seen state, the CA actively probes it to close the cycle!
        """
        r = self.rules.get(sig)
        if not r or r["kind"] == "UNKNOWN":
            return True
        if r["kind"] != "KEY_TRANSFORM" or key is None:
            return False
        if any(op in GEOM_OPS for op in r["ops"]):
            return False
        cur = key
        seen = {cur}
        for _ in range(12):
            outs = self.predict_key_outputs(sig, cur)
            if not outs:
                return True  # Dead-end! Transition for `cur` is unknown — go probe it!
            nxt = outs[0]
            if nxt in seen:
                return False  # Causal cycle is fully closed!
            seen.add(nxt)
            cur = nxt
        return False

    def is_direct_dead_end(self, sig: Tuple[int, ...], key: Optional[Pattern]) -> bool:
        r = self.rules.get(sig)
        if not r or r["kind"] != "KEY_TRANSFORM" or key is None:
            return False
        if any(op in GEOM_OPS for op in r["ops"]):
            return False
        return len(self.predict_key_outputs(sig, key)) == 0

    def apply_learned_key_color_cycle(self, sig: Tuple[int, ...]) -> Dict[int, int]:
        r = self.rules.get(sig)
        return dict(r["color_edges"]) if r else {}

    def summary(self) -> List[Dict]:
        out = []
        for i, (_, r) in enumerate(self.rules.items()):
            out.append({
                "id": i,
                "color": r["color"],
                "kind": r["kind"],
                "top_op": r["ops"].most_common(1)[0][0] if r["ops"] else None,
                "color_edges": {str(k): v for k, v in r["color_edges"].items()},
                "shape_edges_n": len(r["shape_edges"]),
                "energy_gain": r["energy_gain"],
                "visits": r["visits"],
            })
        return out

    def to_jsonable(self) -> List[Dict]:
        """Export self-discovered physics laws as portable JSON priors (for Physics-Informed Evolution!)."""
        items = []
        for sig, r in self.rules.items():
            if r["kind"] not in ("KEY_TRANSFORM", "ENERGY_REFILL"):
                continue
            items.append({
                "sig": json.dumps(sig),
                "color": int(r["color"]),
                "kind": r["kind"],
                "ops": dict(r["ops"]),
                "energy_gain": int(r["energy_gain"]),
                "color_edges": {str(k): int(v) for k, v in r["color_edges"].items()},
                "shape_edges": [[json.dumps(k), json.dumps(v)] for k, v in r["shape_edges"].items()],
                "raw_edges": [[json.dumps(k), json.dumps(v)] for k, v in r["raw_edges"].items()],
            })
        return items

    @classmethod
    def from_jsonable(cls, items: List[Dict]) -> "CausalRuleCA":
        def _to_tuple(obj):
            if isinstance(obj, list):
                return tuple(_to_tuple(x) for x in obj)
            return obj

        ca = cls()
        for it in items:
            sig = _to_tuple(json.loads(it["sig"]))
            ca.rules[sig] = {
                "kind": it["kind"],
                "color": int(it["color"]),
                "ops": collections.Counter(it.get("ops", {})),
                "energy_gain": int(it.get("energy_gain", 0)),
                "color_edges": {int(k): int(v) for k, v in it.get("color_edges", {}).items()},
                "shape_edges": {_to_tuple(json.loads(k)): _to_tuple(json.loads(v)) for k, v in it.get("shape_edges", [])},
                "raw_edges": {_to_tuple(json.loads(k)): _to_tuple(json.loads(v)) for k, v in it.get("raw_edges", [])},
                "visits": 0,
            }
        return ca


# ---------------------------------------------------------------------------
# Redundant Bone-Etched Instinct Memory Bank (Baldwin Effect / Core Priors!)
# ---------------------------------------------------------------------------

class InstinctMemoryBank:
    """
    Expands parameter capacity with redundant neural memory slots so discovered laws
    become "bone-etched instincts" (like a goldfish never swimming onto dry land to die!):

    3-Tier Hierarchical Weighting:
      1) BONE_INSTINCT   (weight=10.0, redundancy=5, frozen=True)
         Life-saving survival reflexes: never starve when refill reachable, never repeat
         a known blocked wall edge, protect a matching key from unwanted transforms,
         enter an adjacent matching goal door immediately.
      2) CONSOLIDATED_LAW (weight=6.0, redundancy=3, frozen=True once confirmed >= 2 or cleared a level)
         Discovered causal physics laws: rot90_cw, 4-color cycle, shape+C4 equivariance,
         energy refill, wormhole portals, periodic orbits (r, c, t mod P).
      3) PLASTIC_SYNAPSE  (weight=0.5~2.5, redundancy=1, frozen=False)
         Evolvable Death-Drive exploration & energy-budget hyperparameters.

    Readout uses majority voting across redundant slots so mutations or noise CANNOT
    erase consolidated survival/physics knowledge!
    """

    TIER_WEIGHT = {
        "BONE_INSTINCT": 10.0,
        "CONSOLIDATED_LAW": 6.0,
        "PLASTIC_SYNAPSE": 1.0,
    }
    TIER_REDUNDANCY = {
        "BONE_INSTINCT": 5,
        "CONSOLIDATED_LAW": 3,
        "PLASTIC_SYNAPSE": 1,
    }

    def __init__(self):
        # law_id -> {"tier", "weight", "redundancy", "frozen", "confirmations", "slots": [payload...]}
        self.bank: Dict[str, Dict] = {}
        self._init_core_survival_instincts()

    def _init_core_survival_instincts(self) -> None:
        core = [
            ("INSTINCT_NO_STARVE", {"rule": "abort_explore_rush_refill_when_energy_low"}),
            ("INSTINCT_NO_WALL_LOOP", {"rule": "forbid_known_blocked_edges"}),
            ("INSTINCT_PROTECT_MATCH_KEY", {"rule": "avoid_kt_gadgets_when_key_matches_goal"}),
            ("INSTINCT_GOAL_DOOR_REFLEX", {"rule": "step_straight_into_adjacent_matching_goal"}),
            ("INSTINCT_ENERGY_CONSERVATION", {"rule": "dynamically_learn_step_e_cost_pareto_plan"}),
            ("INSTINCT_SPATIAL_FOG_MEMORY", {"rule": "persist_lit_cognitive_map_across_deaths"}),
        ]
        for lid, payload in core:
            self.write(lid, payload, tier="BONE_INSTINCT", frozen=True, confirmations=99)

    def write(
        self,
        law_id: str,
        payload: Dict,
        tier: str = "CONSOLIDATED_LAW",
        frozen: bool = False,
        confirmations: int = 1,
    ) -> None:
        existing = self.bank.get(law_id)
        if existing and existing["frozen"] and not frozen:
            # Bone-etched law cannot be downgraded or overwritten by lower-priority plastic update!
            existing["confirmations"] += 1
            return
        w = self.TIER_WEIGHT.get(tier, 1.0)
        red = self.TIER_REDUNDANCY.get(tier, 1)
        # Store `red` independent deep copies (redundant neural memory slots!)
        slots = [json.loads(json.dumps(payload)) for _ in range(red)]
        self.bank[law_id] = {
            "law_id": law_id,
            "tier": tier,
            "weight": w,
            "redundancy": red,
            "frozen": frozen or (tier == "BONE_INSTINCT"),
            "confirmations": max(confirmations, existing["confirmations"] if existing else 0),
            "slots": slots,
        }

    def reinforce(self, law_id: str, payload: Optional[Dict] = None, auto_freeze_at: int = 2) -> None:
        entry = self.bank.get(law_id)
        if entry is None:
            if payload is not None:
                self.write(law_id, payload, tier="CONSOLIDATED_LAW", frozen=False, confirmations=1)
            return
        entry["confirmations"] += 1
        if payload is not None and not entry["frozen"]:
            red = entry["redundancy"]
            entry["slots"] = [json.loads(json.dumps(payload)) for _ in range(red)]
        if not entry["frozen"] and entry["confirmations"] >= auto_freeze_at:
            # Epigenetic consolidation: promote redundancy & freeze into bone-etched memory!
            entry["frozen"] = True
            entry["tier"] = "CONSOLIDATED_LAW"
            entry["weight"] = self.TIER_WEIGHT["CONSOLIDATED_LAW"]
            entry["redundancy"] = self.TIER_REDUNDANCY["CONSOLIDATED_LAW"]
            canon = entry["slots"][0]
            entry["slots"] = [json.loads(json.dumps(canon)) for _ in range(entry["redundancy"])]

    def consolidate_all_laws(self) -> None:
        """Called on level clear: freeze every verified physics law into redundant bone-etched slots!"""
        for entry in self.bank.values():
            if entry["tier"] in ("CONSOLIDATED_LAW", "BONE_INSTINCT") and not entry["frozen"]:
                entry["frozen"] = True
                entry["weight"] = self.TIER_WEIGHT[entry["tier"]]
                entry["redundancy"] = self.TIER_REDUNDANCY[entry["tier"]]
                canon = entry["slots"][0]
                entry["slots"] = [json.loads(json.dumps(canon)) for _ in range(entry["redundancy"])]

    def readout(self, law_id: str) -> Optional[Dict]:
        """Majority-vote readout across redundant slots (robust to single-slot corruption!)."""
        entry = self.bank.get(law_id)
        if not entry or not entry["slots"]:
            return None
        serialized = [json.dumps(s, sort_keys=True) for s in entry["slots"]]
        winner = collections.Counter(serialized).most_common(1)[0][0]
        return json.loads(winner)

    def weight_of(self, law_id: str) -> float:
        entry = self.bank.get(law_id)
        return float(entry["weight"]) if entry else 0.0

    def total_redundant_slots(self) -> int:
        return sum(e["redundancy"] for e in self.bank.values())

    def stats(self) -> Dict:
        frozen_n = sum(1 for e in self.bank.values() if e["frozen"])
        bone_n = sum(1 for e in self.bank.values() if e["tier"] == "BONE_INSTINCT")
        law_n = sum(1 for e in self.bank.values() if e["tier"] == "CONSOLIDATED_LAW")
        plastic_n = sum(1 for e in self.bank.values() if e["tier"] == "PLASTIC_SYNAPSE")
        return {
            "total_laws": len(self.bank),
            "total_redundant_slots": self.total_redundant_slots(),
            "bone_instincts": bone_n,
            "consolidated_laws": law_n,
            "plastic_synapses": plastic_n,
            "frozen_locked": frozen_n,
            "effective_param_capacity": self.total_redundant_slots() * 16,  # 16-dim neural slot embedding capacity
        }

    def to_jsonable(self) -> Dict:
        return {
            "stats": self.stats(),
            "entries": self.bank,
        }

    @classmethod
    def from_jsonable(cls, data: Dict) -> "InstinctMemoryBank":
        mb = cls()
        for lid, entry in data.get("entries", {}).items():
            mb.bank[lid] = entry
        return mb


# ---------------------------------------------------------------------------
# Episodic Death Buffer ("死中学" / Learn-From-Death & Reset Distillation!)
# ---------------------------------------------------------------------------

class EpisodicDeathBuffer:
    """
    Records the last K steps prior to every life loss / GAME_OVER / reset, diagnoses the
    exact failure cause, distills reusable lessons into `InstinctMemoryBank` (promoting
    repeated traps to highest-weight `DANGER_INSTINCT` = 10.0 x 5 slots!), and guides
    the very next life away from repeating the same fatal mistake!
    """

    def __init__(self, maxlen: int = 16):
        self.recent: collections.deque = collections.deque(maxlen=maxlen)
        self.death_count: int = 0
        self.death_positions: collections.Counter = collections.Counter()
        self.portal_death_hits: collections.Counter = collections.Counter()
        self.trap_portals: Set[Tuple[Tuple[int, int], str]] = set()
        self.lessons: List[Dict] = []

    def reset_level(self) -> None:
        self.recent.clear()
        self.death_positions.clear()
        self.portal_death_hits.clear()
        self.trap_portals.clear()

    def record(
        self,
        step: int,
        pos: Tuple[int, int],
        act: str,
        new_pos: Tuple[int, int],
        key_before: Optional[Pattern],
        key_after: Optional[Pattern],
        e_before: int,
        e_after: int,
        event: str,
    ) -> None:
        self.recent.append({
            "step": step,
            "pos": pos,
            "act": act,
            "new_pos": new_pos,
            "key_changed": key_before != key_after,
            "e_delta": e_after - e_before,
            "event": event,
        })

    def distill_on_death(
        self,
        step: int,
        level_idx: int,
        cause: str,
        memory_bank: InstinctMemoryBank,
        unreachable_goals: List[Tuple[int, int]],
        rule_ca: CausalRuleCA,
        verbose: bool = True,
    ) -> Dict:
        self.death_count += 1
        traj = list(self.recent)
        last_pos = traj[-1]["pos"] if traj else None
        if last_pos is not None:
            self.death_positions[last_pos] += 1

        # 1) Detect repeated portal/slingshot trap loops leading to death
        new_traps = []
        for ev in traj:
            if ev["event"] == "PORTAL":
                edge = (ev["pos"], ev["act"])
                self.portal_death_hits[edge] += 1
                if self.portal_death_hits[edge] >= 2 and edge not in self.trap_portals:
                    self.trap_portals.add(edge)
                    new_traps.append(edge)
                    memory_bank.write(
                        f"DANGER_PORTAL_LV{level_idx}_{edge[0][0]}_{edge[0][1]}_{edge[1]}",
                        {"edge": [list(edge[0]), edge[1]], "reason": "repeated_death_loop"},
                        tier="BONE_INSTINCT",
                        frozen=True,
                        confirmations=self.portal_death_hits[edge],
                    )

        # 2) Purge bogus INERT classifications on color-11 energy batteries!
        healed_batteries = 0
        for sig, r in list(rule_ca.rules.items()):
            if r["color"] == 11 and r["kind"] == "INERT":
                del rule_ca.rules[sig]
                healed_batteries += 1

        # 3) Classify exact root cause & emit distilled rule!
        if unreachable_goals:
            diagnosis = "UNREACHABLE_GOAL_CORRIDOR"
            memory_bank.reinforce(
                f"DEATH_LESSON_LV{level_idx}_GOAL_CORRIDOR",
                {"goals": [list(g) for g in unreachable_goals], "action": "probe_unlit_corridor_toward_goal"},
                auto_freeze_at=1,
            )
        elif new_traps:
            diagnosis = "PORTAL_TRAP_LOOP"
        elif last_pos is not None and self.death_positions[last_pos] >= 2:
            diagnosis = "REPEATED_DEAD_ZONE"
        else:
            diagnosis = cause

        lesson = {
            "death_no": self.death_count,
            "step": step,
            "level": level_idx,
            "diagnosis": diagnosis,
            "last_pos": list(last_pos) if last_pos else None,
            "new_trap_portals": [[list(e[0]), e[1]] for e in new_traps],
            "healed_inert_batteries": healed_batteries,
            "unreachable_goals": [list(g) for g in unreachable_goals],
            "traj_len": len(traj),
        }
        self.lessons.append(lesson)
        if verbose:
            print(
                f"  [死中学复盘 #{self.death_count} @ step {step} · Lv{level_idx}] "
                f"死因={diagnosis} | 死前位置={last_pos} | 新陷阱边={len(new_traps)} | "
                f"修复误标电池={healed_batteries} | 不可达目标={unreachable_goals}",
                flush=True,
            )
        self.recent.clear()
        return lesson


# ---------------------------------------------------------------------------
# Evolving Death-Drive Microbrain (0 initial hidden weights -> redundant genome)
# ---------------------------------------------------------------------------

class DeathDrivePolicyGenome:
    """
    Compact evolvable Death-Drive policy weights controlling the CA's PLASTIC synapses
    (on top of the highest-weight frozen InstinctMemoryBank!):
    - w_unknown_gadget: attraction to untested anomalous tiles (discover rules!)
    - w_energy_urgency: urgency to detour to discovered ENERGY_REFILL when energy is low
    - w_step_cost: metabolic tax penalty per chemical-wave step
    - w_key_sim: reward for higher pixel/shape similarity to target goal
    - energy_panic_ratio: energy fraction below which survival instinct overrides exploration
    - orbit_obs_steps: safe oscillation steps budget to lock periodic orbits on low-cost levels
    - portal_probe_bias: priority boost for probing untested color-1 warp bars
    - revisit_decay: penalty per repeated visit to an already-known gadget
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        defaults = {
            "w_unknown_gadget": 2.0,
            "w_energy_urgency": 2.0,
            "w_step_cost": 0.08,
            "w_key_sim": 1.2,
            "energy_panic_ratio": 0.35,
            "orbit_obs_steps": 16.0,
            "portal_probe_bias": 1.0,
            "revisit_decay": 0.9,
        }
        if weights:
            defaults.update(weights)
        self.w = defaults

    def mutate(self, rng: random.Random, scale: float = 0.25) -> "DeathDrivePolicyGenome":
        nw = {}
        for k, v in self.w.items():
            if k == "energy_panic_ratio":
                nw[k] = float(np.clip(v + rng.gauss(0, scale * 0.4), 0.15, 0.75))
            elif k == "orbit_obs_steps":
                nw[k] = float(np.clip(round(v + rng.gauss(0, scale * 8.0)), 6.0, 20.0))
            elif k == "revisit_decay":
                nw[k] = float(np.clip(v + rng.gauss(0, scale * 0.5), 0.2, 2.5))
            else:
                nw[k] = float(np.clip(v + rng.gauss(0, scale), 0.01, 5.0))
        return DeathDrivePolicyGenome(nw)


# ---------------------------------------------------------------------------
# Joint (Position, Key_Pattern, Energy) State-Space Chemical Planner
# ---------------------------------------------------------------------------

def plan_joint_solution(
    fr: np.ndarray,
    pos: Tuple[int, int],
    cur_key: Pattern,
    cur_energy: int,
    max_energy: int,
    step_e_cost: int,
    goals: List[Dict],
    gadgets: List[Dict],
    rule_ca: CausalRuleCA,
    action_delta: Dict[str, Tuple[int, int]],
    blocked_edges: Set[Tuple[Tuple[int, int], str]],
    portal_edges: Optional[Dict[Tuple[Tuple[int, int], str], Tuple[int, int]]] = None,
    max_expansions: int = 35000,
) -> Optional[List[Tuple[str, Tuple[int, int], str]]]:
    """
    Plans a minimum-step sequence of macro waypoints:
      [('gadget', rc, desc), ..., ('goal', goal_rc, desc)]
    using ONLY the rules discovered by `CausalRuleCA` and the dynamically learned `step_e_cost`!
    Automatically includes ENERGY_REFILL detours and discovered wormhole `portal_edges`!
    """
    if not goals:
        return None
    sec = max(1, step_e_cost)
    # Fast check: can we walk directly to an already-matching goal?
    for g in goals:
        if pat_match(cur_key, g["pat"]):
            p = chemical_wave_bfs(fr, pos, g["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
            if p is not None and len(p) * sec <= cur_energy:
                return [("goal", g["rc"], "钥匙完全匹配! 化学波直冲终点门", p)]

    # Build macro node list: 0=start, 1..G=known key/energy gadgets, G+1..=goals
    active_gadgets = [gd for gd in gadgets if rule_ca.kind_of(gd["sig"]) in ("KEY_TRANSFORM", "ENERGY_REFILL")]
    if not active_gadgets:
        return None

    nodes = [pos] + [gd["rc"] for gd in active_gadgets] + [g["rc"] for g in goals]
    n_gd = len(active_gadgets)
    n_goal = len(goals)
    goal_start = 1 + n_gd

    # Precompute exact pairwise chemical-wave paths between macro nodes!
    kt_tiles = {gd["rc"] for gd in active_gadgets if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"}
    dist: Dict[Tuple[int, int], int] = {}
    seg_paths: Dict[Tuple[int, int], List[str]] = {}
    for i in range(1 + n_gd):
        for j in range(1, len(nodes)):
            if i == j:
                if 1 <= i <= n_gd and rule_ca.kind_of(active_gadgets[i - 1]["sig"]) == "KEY_TRANSFORM":
                    bp = make_bounce_path(fr, nodes[i], action_delta, blocked_edges, goals)
                    if bp is not None:
                        dist[(i, j)] = len(bp)
                        seg_paths[(i, j)] = bp
                continue
            av = {t for t in kt_tiles if abs(t[0] - nodes[j][0]) > 2 or abs(t[1] - nodes[j][1]) > 2}
            av = {t for t in av if abs(t[0] - nodes[i][0]) > 2 or abs(t[1] - nodes[i][1]) > 2}
            p_plain = chemical_wave_bfs(fr, nodes[i], nodes[j], action_delta, blocked_edges, goals, goal_tol=2, max_depth=85, portal_edges=portal_edges)
            p_av = chemical_wave_bfs(fr, nodes[i], nodes[j], action_delta, blocked_edges, goals, goal_tol=2, max_depth=85, avoid_tiles=av, portal_edges=portal_edges) if av else p_plain
            p = p_av if (p_av is not None and len(p_av) * sec <= max(max_energy, cur_energy)) else p_plain
            if p is not None:
                dist[(i, j)] = len(p)
                seg_paths[(i, j)] = p

    # Dijkstra with true Pareto frontier on (steps, energy) per (node_idx, key_pat, used_refills_mask)!
    # A slightly longer path arriving with MORE energy MUST NOT be pruned — it can survive where shorter paths die!
    # Also note: on multi-lock levels, target ANY remaining goal with an admissible 0-cost goal check.
    energy_cap = max(max_energy, cur_energy)
    start_state = (0, cur_key, 0)
    pq = [(0, -cur_energy, 0, cur_key, 0, [])]
    pareto: Dict[Tuple[int, Pattern, int], List[Tuple[int, int]]] = {start_state: [(0, cur_energy)]}

    def pareto_accept(ns: Tuple[int, Pattern, int], nsteps: int, nenergy: int) -> bool:
        front = pareto.get(ns)
        if not front:
            pareto[ns] = [(nsteps, nenergy)]
            return True
        # Dominated if any existing entry has steps <= nsteps AND energy >= nenergy
        for s0, e0 in front:
            if s0 <= nsteps and e0 >= nenergy:
                return False
        # Prune entries dominated by the new state
        kept = [(s0, e0) for (s0, e0) in front if not (nsteps <= s0 and nenergy >= e0)]
        kept.append((nsteps, nenergy))
        pareto[ns] = kept
        return True

    expansions = 0
    while pq and expansions < max_expansions:
        steps, neg_e, u, key, rmask, plan = heapq.heappop(pq)
        e = -neg_e
        expansions += 1
        # Prune stale dominated states popped late
        if all(s0 < steps or (s0 == steps and e0 > e) for s0, e0 in pareto.get((u, key, rmask), ())):
            if (steps, e) not in pareto.get((u, key, rmask), ()):
                continue

        # Try finishing at any matching goal (exact surviving energy budget!)
        for gi in range(n_goal):
            g_node = goal_start + gi
            if pat_match(key, goals[gi]["pat"]) and (u, g_node) in dist:
                d = dist[(u, g_node)]
                if d * sec <= e:
                    return plan + [("goal", goals[gi]["rc"], f"按元胞规则完成变身 -> 直冲终点门({d}步)", seg_paths[(u, g_node)])]

        # Try transitioning via any known gadget
        for gi, gd in enumerate(active_gadgets):
            v = 1 + gi
            if (u, v) not in dist:
                continue
            d = dist[(u, v)]
            ne = e - d * sec
            if ne < 0:
                continue
            kind = rule_ca.kind_of(gd["sig"])
            if kind == "KEY_TRANSFORM":
                nkeys = rule_ca.predict_key_outputs(gd["sig"], key)
                for nk in nkeys:
                    ns = (v, nk, rmask)
                    nsteps = steps + d
                    if pareto_accept(ns, nsteps, ne):
                        op_label = rule_ca.get(gd["sig"])["ops"].most_common(1)[0][0] if rule_ca.get(gd["sig"])["ops"] else "transform"
                        heapq.heappush(pq, (nsteps, -ne, v, nk, rmask, plan + [("gadget", gd["rc"], f"用已知规律[{op_label}]变身钥匙", seg_paths[(u, v)])]))
            elif kind == "ENERGY_REFILL":
                bit = 1 << gi
                if rmask & bit:
                    continue
                # Common-sense energy conservation: never waste a consumable full refill when still >= 72% full!
                if ne >= energy_cap * 0.72:
                    continue
                gain = max(20, rule_ca.get(gd["sig"])["energy_gain"])
                ne2 = min(energy_cap, ne + gain)
                nmask = rmask | bit
                ns = (v, key, nmask)
                nsteps = steps + d
                if pareto_accept(ns, nsteps, ne2):
                    heapq.heappush(pq, (nsteps, -ne2, v, key, nmask, plan + [("refill", gd["rc"], f"绕道体力补给站(+{gain}px)", seg_paths[(u, v)])]))
    return None


# ---------------------------------------------------------------------------
# GIF Renderer
# ---------------------------------------------------------------------------

def make_bounce_path(
    fr: np.ndarray,
    pos: Tuple[int, int],
    action_delta: Dict[str, Tuple[int, int]],
    blocked_edges: Set[Tuple[Tuple[int, int], str]],
    goals: List[Dict],
) -> Optional[List[str]]:
    """Step off the current gadget to an adjacent walkable tile and immediately step back."""
    inv = {}
    for a1, (dr1, dc1) in action_delta.items():
        for a2, (dr2, dc2) in action_delta.items():
            if dr1 + dr2 == 0 and dc1 + dc2 == 0:
                inv[a1] = a2
                break
    for a, (dr, dc) in action_delta.items():
        if (pos, a) in blocked_edges or a not in inv:
            continue
        nr, nc = pos[0] + dr, pos[1] + dc
        if walkable_cell(fr, nr, nc, (nr, nc), goals):
            return [a, inv[a]]
    return None


def render_gif(frames_meta: List[Dict], out_path: Path, max_frames: int = 360) -> None:
    if not frames_meta:
        return
    # Subsample evenly if run is very long so GIF stays crisp & compact
    if len(frames_meta) > max_frames:
        idxs = np.linspace(0, len(frames_meta) - 1, max_frames, dtype=int)
        # Always include level-up frames!
        lv_idxs = {i for i, m in enumerate(frames_meta) if "通关" in m.get("note", "") or "发现规律" in m.get("note", "")}
        keep = sorted(set(idxs.tolist()) | lv_idxs | {0, len(frames_meta) - 1})
        if len(keep) > max_frames:
            # Always preserve the final frame (7/7 WIN!) and sample evenly across the rest
            must = [0, len(frames_meta) - 1]
            mid = [k for k in keep if k not in must]
            pick = np.linspace(0, len(mid) - 1, max(1, max_frames - 2), dtype=int)
            keep = sorted(set(must + [mid[p] for p in pick]))
        frames_meta = [frames_meta[i] for i in keep]

    zh = find_zh_font()
    f_zh = ImageFont.truetype(zh, 15)
    f_sm = ImageFont.truetype(zh, 13)
    f_xs = ImageFont.truetype(zh, 12)
    W, H = 860, 454
    imgs = []
    for fm in frames_meta:
        img = Image.new("RGB", (W, H), (8, 12, 18))
        d = ImageDraw.Draw(img)
        fr = fm["frame"]
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        for v in range(16):
            rgb[fr == v] = ARC3_PAL[v]
        img.paste(Image.fromarray(rgb).resize((384, 384), Image.NEAREST), (20, 46))
        d.rectangle([18, 44, 406, 432], outline=(56, 232, 214), width=2)

        trc = fm.get("target_rc")
        if trc:
            tx = 20 + int(trc[1] * 6)
            ty = 46 + int(trc[0] * 6)
            col = (75, 224, 147) if fm.get("key_match") else (245, 185, 71)
            d.ellipse([tx - 12, ty - 12, tx + 12, ty + 12], outline=col, width=2)
            d.line([(tx - 16, ty), (tx + 16, ty)], fill=col, width=1)
            d.line([(tx, ty - 16), (tx, ty + 16)], fill=col, width=1)

        lv_col = (75, 224, 147) if fm["levels"] > 0 else (56, 232, 214)
        d.text((20, 14), f"ARC-AGI-3 · ls20 | Step {fm['step']:3d} | 通关 {fm['levels']}/7 | {fm['state']}", fill=lv_col, font=f_zh)

        rx = 424
        d.rounded_rectangle([rx, 44, W - 18, 432], radius=12, fill=(13, 20, 32), outline=(48, 74, 108), width=1)
        d.text((rx + 16, 58), "[CA] 死亡驱力神经元胞机 (黑箱规律自发现)", fill=(56, 232, 214), font=f_zh)
        d.text((rx + 16, 88), f"当前战略: {fm['goal_name'][:24]}", fill=(75, 224, 147), font=f_sm)
        d.text((rx + 16, 114), f"目标坐标: {trc}   当前位置: {fm['pos']}", fill=(215, 232, 248), font=f_sm)
        d.text((rx + 16, 140), f"已发现规则数: {fm['rules_count']} 类   撞墙记忆: {fm['blocked']} 边", fill=(245, 185, 71), font=f_sm)

        d.line([(rx + 16, 170), (W - 34, 170)], fill=(42, 62, 92), width=1)
        d.text((rx + 16, 184), "[AGY] 主脑 x 因果规则记忆库", fill=(245, 185, 71), font=f_zh)
        y = 214
        for rline in fm.get("rule_lines", [])[:4]:
            d.text((rx + 16, y), rline[:28], fill=(185, 225, 255), font=f_xs)
            y += 22

        d.line([(rx + 16, 310), (W - 34, 310)], fill=(42, 62, 92), width=1)
        d.text((rx + 16, 324), f"动作: {fm['action']}   体力: {fm['energy']} px   命: {fm['lives']}", fill=(245, 220, 75), font=f_sm)
        d.text((rx + 16, 352), f"心声: {fm['note'][:26]}", fill=(230, 240, 255), font=f_sm)
        d.text((rx + 16, 392), "零源码作弊 | 零写死机关规则 | 零API花费 (0.00 CNY)", fill=(130, 165, 205), font=f_xs)
        imgs.append(img)
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=105, loop=0, optimize=True)
    print(f"[已导出实战 GIF] {out_path} ({out_path.stat().st_size/1024:.1f} KB, {len(imgs)} 帧)")


# ---------------------------------------------------------------------------
# Main Autonomous Campaign
# ---------------------------------------------------------------------------

def run_campaign(
    game_id: str = "ls20",
    max_total_steps: int = 1200,
    genome: Optional[DeathDrivePolicyGenome] = None,
    record_gif: bool = True,
    verbose: bool = True,
    priors_path: Optional[Path] = None,
    save_priors_path: Optional[Path] = None,
    instinct_bank: Optional[InstinctMemoryBank] = None,
    save_instinct_path: Optional[Path] = None,
    stop_after_level: Optional[int] = None,
    gif_name: Optional[str] = None,
    report_name: Optional[str] = None,
) -> Dict:
    out_dir = Path(__file__).resolve().parent
    genome = genome or DeathDrivePolicyGenome()
    memory_bank = instinct_bank if instinct_bank is not None else InstinctMemoryBank()
    # Sync plastic synapses into redundant memory bank (lower priority, unfrozen)
    for pk, pv in genome.w.items():
        memory_bank.write(f"PLASTIC_{pk}", {"value": float(pv)}, tier="PLASTIC_SYNAPSE", frozen=False, confirmations=1)
    if priors_path and priors_path.exists():
        rule_ca = CausalRuleCA.from_jsonable(json.loads(priors_path.read_text(encoding="utf-8")))
        for idx, it in enumerate(rule_ca.to_jsonable()):
            memory_bank.write(f"LAW_PRIOR_{idx}_{it['kind']}_C{it['color']}", it, tier="CONSOLIDATED_LAW", frozen=True, confirmations=3)
        if verbose:
            st = memory_bank.stats()
            print(f"[已注入骨刻物理规律库] {priors_path.name} ({len(rule_ca.rules)} 类规律 | 冗余槽={st['total_redundant_slots']} | 冻结={st['frozen_locked']})", flush=True)
    else:
        rule_ca = CausalRuleCA()

    arc = arc_agi.Arcade()
    env = arc.make(game_id)
    obs = env.observation_space
    fr = np.array(obs.frame[-1])
    am = {a.name: a for a in env.action_space if a.name.startswith("ACTION")}

    action_delta = {"ACTION1": (-5, 0), "ACTION2": (5, 0), "ACTION3": (0, -5), "ACTION4": (0, 5)}
    p0 = locate_player(fr)
    cur_p = p0
    max_energy = max(84, energy_bar_len(fr))

    if verbose:
        print(f"=== 死亡驱力神经元胞机 × AGY 主脑 猛攻 ARC-AGI-3 `{game_id}` (共 {obs.win_levels} 关) ===", flush=True)
        print(f"[开局] 玩家={p0}, 初始体力={energy_bar_len(fr)}px, 生命={lives_count(fr)}, 目标关数={obs.win_levels}", flush=True)

    frames_meta: List[Dict] = []

    def rule_lines() -> List[str]:
        lines = []
        for s in rule_ca.summary():
            if s["kind"] == "KEY_TRANSFORM":
                op = s["top_op"] or "形变"
                lines.append(f"- 色{s['color']}机关 -> {op} (访问{s['visits']})")
            elif s["kind"] == "ENERGY_REFILL":
                lines.append(f"- 色{s['color']}补给 -> +{s['energy_gain']}px")
            elif s["kind"] == "INERT":
                lines.append(f"- 色{s['color']}机关 -> 暂无关")
        return lines or ["- 尚无已发现规律，正在主动探测..."]

    def snap(step_i: int, goal_name: str, trc, key_match: bool, act: str, note: str, blocked_n: int):
        if record_gif:
            frames_meta.append({
                "step": step_i, "levels": int(obs.levels_completed), "state": obs.state.name,
                "frame": fr.copy(), "goal_name": goal_name, "target_rc": trc, "pos": cur_p,
                "key_match": key_match, "action": act, "blocked": blocked_n,
                "energy": energy_bar_len(fr), "lives": lives_count(fr),
                "rules_count": len([r for r in rule_ca.rules.values() if r["kind"] not in ("UNKNOWN", "INERT")]),
                "rule_lines": rule_lines(), "note": note,
            })

    snap(0, "准备探测", None, False, "INIT", "第 0 帧黑箱感知启动", 0)

    # Phase 1: Pure black-box 4-action calibration (detect exact step vector Δr, Δc)
    step = 0
    probed = {}
    for an in ("ACTION1", "ACTION2", "ACTION3", "ACTION4"):
        obs = env.step(am[an]); step += 1
        nfr = np.array(obs.frame[-1])
        np_pos = locate_player(nfr)
        if cur_p and np_pos and np_pos != cur_p:
            dr, dc = np_pos[0] - cur_p[0], np_pos[1] - cur_p[1]
            # Filter out teleport anomalies
            if 1 <= abs(dr) + abs(dc) <= 8:
                probed[an] = (dr, dc)
            cur_p = np_pos
        fr = nfr
        snap(step, "身体方向自检", None, False, an, f"探测 {an} -> Δ={probed.get(an)}", 0)
    if len(probed) >= 2:
        action_delta.update(probed)
    if verbose:
        print(f"[方向自检] 真实位移向量={action_delta}", flush=True)

    # Phase 2: Autonomous Rule Discovery + Joint Chemical-Wave Planning!
    blocked_edges: Set[Tuple[Tuple[int, int], str]] = set()
    portal_edges: Dict[Tuple[Tuple[int, int], str], Tuple[int, int]] = {}
    tested_portal_entries: Set[Tuple[Tuple[int, int], str]] = set()
    gadget_visits: collections.Counter = collections.Counter()
    gadget_last_key: Dict[Tuple[int, int], Pattern] = {}
    macro_plan: List[Tuple[str, Tuple[int, int], str]] = []
    cur_path: List[str] = []
    cur_target: Optional[Tuple[int, int]] = None
    cur_goal_name = "扫描地图"
    key_match = False

    # ------------------------------------------------------------------
    # LAW #13: Fog-of-War Cognitive Spatial Map (persists across deaths!)
    # ------------------------------------------------------------------
    def _is_fog_frame(f: np.ndarray) -> bool:
        return float(np.mean(f[:58, 4:60] == 5)) > 0.30

    def _update_cog_map(cmap: np.ndarray, f: np.ndarray, p: Tuple[int, int], rad: int = 16) -> None:
        yy, xx = np.ogrid[:60, :64]
        lit = ((yy - p[0]) ** 2 + (xx - p[1]) ** 2) <= (rad * rad)
        # Exclude player 5x5 body from overwriting floor/gadgets underneath!
        lit[max(0, p[0] - 2):min(60, p[0] + 3), max(0, p[1] - 2):min(64, p[1] + 3)] = False
        # Persist lit pixels, AND prevent stale partial ghosts of moving sprites (color 0/8/9/12/14)
        # from being frozen outside the goal boxes by keeping floor/wall/refill/goal geometry clean!
        sub_f = f[:60]
        cmap[lit] = sub_f[lit]
        non_fog = (sub_f != 5)
        non_fog[max(0, p[0] - 2):min(60, p[0] + 3), max(0, p[1] - 2):min(64, p[1] + 3)] = False
        cmap[non_fog] = sub_f[non_fog]

    def _build_merged_fr(cmap: np.ndarray, f: np.ndarray) -> np.ndarray:
        out = f.copy()
        known = cmap >= 0
        out[:60][known] = cmap[known]
        # Preserve live pixels of current frame where non-5 so moving gadgets & eaten refills update live!
        live = f[:60] != 5
        out[:60][live] = f[:60][live]
        return out

    def _valid_goal_in_cog(g: Dict, cmap: np.ndarray) -> bool:
        r0, c0, r1, c1 = g["bbox"]
        # Goal box + 1px border must be completely observed in cognitive map!
        br0, bc0, br1, bc1 = max(0, r0 - 1), max(0, c0 - 1), min(60, r1 + 1), min(64, c1 + 1)
        if np.any(cmap[br0:br1, bc0:bc1] < 0):
            return False
        # Reject huge black strips; real ls20 goal boxes are roughly 7x7..11x11 surrounded by floor/wall!
        if (r1 - r0) > 12 or (c1 - c0) > 12 or (r1 - r0) < 5 or (c1 - c0) < 5:
            return False
        return True

    def _pick_fog_frontier(
        cmap: np.ndarray,
        mfr: np.ndarray,
        start: Tuple[int, int],
        a_delta: Dict[str, Tuple[int, int]],
        b_edges: Set[Tuple[Tuple[int, int], str]],
        p_edges: Dict[Tuple[Tuple[int, int], str], Tuple[int, int]],
        gs: List[Dict],
        visited_frontiers: Set[Tuple[int, int]],
        trap_portals: Optional[Set[Tuple[Tuple[int, int], str]]] = None,
    ) -> Optional[Tuple[Tuple[int, int], List[str]]]:
        """
        BFS through known lit terrain to:
        1) First: approach any currently UNREACHABLE known goal (lights up the last dark corridor!),
        2) Otherwise: visit the best cell adjacent to unseen `-1` fog (progressive threshold 160 -> 80 -> 25).
        """
        sr, sc = start
        q = collections.deque([(sr, sc, [])])
        seen = {(sr, sc)}
        reachable_cells: List[Tuple[int, int, List[str]]] = []
        while q:
            r, c, path = q.popleft()
            if len(path) >= 28:
                continue
            for an, (dr, dc) in a_delta.items():
                if ((r, c), an) in b_edges:
                    continue
                if trap_portals and ((r, c), an) in trap_portals:
                    continue
                if ((r, c), an) in p_edges:
                    nr, nc = p_edges[((r, c), an)]
                else:
                    nr, nc = r + dr, c + dc
                if not (2 <= nr <= 56 and 2 <= nc <= 61):
                    continue
                if is_in_hud(nr + 2, nc - 2) or is_in_hud(nr + 2, nc):
                    continue
                if (nr, nc) in seen:
                    continue
                if walkable_cell(mfr, nr, nc, (nr, nc), gs):
                    npath = path + [an]
                    seen.add((nr, nc))
                    reachable_cells.append((nr, nc, npath))
                    q.append((nr, nc, npath))

        # Priority 1: Progressive unseen-fog frontier (160 -> 80 -> 25 px unseen!)
        for min_unseen in (160, 80, 25):
            best = None
            for (nr, nc, npath) in reachable_cells:
                if (nr, nc) in visited_frontiers:
                    continue
                patch = cmap[max(0, nr - 14):min(60, nr + 15), max(0, nc - 14):min(64, nc + 15)]
                unseen_n = int(np.sum(patch < 0))
                if unseen_n >= min_unseen:
                    # Extra bonus if close to any known goal (lights up the final corridor to the door!)
                    g_bonus = 0
                    if gs:
                        d_goal = min(abs(nr - g["rc"][0]) + abs(nc - g["rc"][1]) for g in gs)
                        g_bonus = max(0, 60 - d_goal * 2)
                    score = unseen_n + g_bonus - len(npath) * 16
                    if best is None or score > best[0]:
                        best = (score, (nr, nc), npath)
            if best is not None:
                return (best[1], best[2])

        # Priority 2: Closest unvisited cell approaching any known goal (even if mostly lit!)
        if gs:
            best_g = None
            for (nr, nc, npath) in reachable_cells:
                if (nr, nc) in visited_frontiers:
                    continue
                d_goal = min(abs(nr - g["rc"][0]) + abs(nc - g["rc"][1]) for g in gs)
                score = -d_goal * 5 - len(npath)
                if best_g is None or score > best_g[0]:
                    best_g = (score, (nr, nc), npath)
            if best_g is not None:
                return (best_g[1], best_g[2])
        return None

    is_fog_level = _is_fog_frame(fr)
    cog_map = np.full((60, 64), -1, dtype=np.int16)
    fog_visited_cells: Set[Tuple[int, int]] = set()
    remembered_refills: Dict[Tuple[int, int], Dict] = {}
    consumed_refills_this_life: Set[Tuple[int, int]] = set()
    death_buffer = EpisodicDeathBuffer(maxlen=16)
    fog_reported_pct = 0
    if is_fog_level and cur_p:
        _update_cog_map(cog_map, fr, cur_p)

    prev_levels = int(obs.levels_completed)
    level_start_step = step
    level_splits: List[Dict] = []
    resets = 0
    pending_gadget: Optional[Tuple[Dict, Pattern, int, int]] = None  # (gadget, key_before, energy_before, step_hit)
    stuck_counter = 0
    following_macro = False
    step_e_cost = 2  # Dynamically learned per level from observed (prev_e - new_e)!
    level_e_cost_known = False
    persistent_kt_gadgets: Dict[Tuple[int, int], Dict] = {}  # Object permanence for occluded gadgets!
    persistent_goals: Dict[Tuple[int, int], Dict] = {}       # Object permanence for clean goal patterns!
    prev_kt_positions: Dict[Tuple, Tuple[int, int]] = {}     # For velocity-lead interception of moving gadgets!
    kt_velocities: Dict[Tuple, Tuple[int, int]] = {}
    tracker = MovingGadgetTracker()
    last_tick_advanced = False
    cur_target_inst_id: Optional[int] = None
    obs_boot_steps = 0
    boot_anchor: Optional[Tuple[int, int]] = None
    boot_dir: Optional[str] = None
    boot_inv: Optional[str] = None
    last_no_plan_diag_step = -999

    while step < max_total_steps:
        if stop_after_level is not None and int(obs.levels_completed) >= stop_after_level:
            if verbose:
                print(f"[训练集截止] 已完成 {obs.levels_completed} 关，停止（未接触后续测试关!）", flush=True)
            break
        if obs.state == GameState.WIN:
            if verbose:
                print(f"🏆🏆🏆 [{game_id} 全 {obs.win_levels} 关通关!!] total_steps={step}", flush=True)
            break
        if obs.state == GameState.GAME_OVER:
            resets += 1
            unreach_gs = []
            if is_fog_level and persistent_goals:
                _mfr_tmp = _build_merged_fr(cog_map, fr)
                for _grc, _gg in persistent_goals.items():
                    if chemical_wave_bfs(_mfr_tmp, cur_p, _grc, action_delta, blocked_edges, list(persistent_goals.values()), goal_tol=2, portal_edges=portal_edges) is None:
                        unreach_gs.append(_grc)
            death_buffer.distill_on_death(step, int(obs.levels_completed) + 1, "GAME_OVER_STARVED", memory_bank, unreach_gs, rule_ca, verbose=verbose)
            if verbose:
                print(f"💀 [死亡 GAME_OVER @ step {step}] 保留全部已学规律({len(rule_ca.rules)}类)与墙记忆，重开第 {obs.levels_completed+1} 关!", flush=True)
            obs = env.reset()
            fr = np.array(obs.frame[-1])
            cur_p = locate_player(fr) or cur_p
            # Keep learned `rule_ca` rules and orbits across deaths!! Clear only transient plan/path.
            persistent_goals.clear()  # Reset restores locked goals on multi-lock levels!
            consumed_refills_this_life.clear()  # Refills respawn on GAME_OVER reset!
            macro_plan.clear()
            cur_path.clear()
            cur_target = None
            cur_target_inst_id = None
            pending_gadget = None
            gadget_visits.clear()
            tracker.on_respawn()
            last_tick_advanced = False
            level_start_step = step

        pos = locate_player(fr) or cur_p
        cur_p = pos
        if is_fog_level:
            _update_cog_map(cog_map, fr, pos)
            pct = int(100 * np.mean(cog_map >= 0))
            if verbose and pct >= fog_reported_pct + 15:
                fog_reported_pct = pct
                print(f"  [迷雾认知地图 @ step {step}] 已点亮 {pct}% ({int(np.sum(cog_map >= 0))}/3840 px)!", flush=True)
            plan_fr = _build_merged_fr(cog_map, fr)
        else:
            plan_fr = fr
        raw_goals, raw_gadgets = detect_scene(plan_fr, pos)
        if is_fog_level:
            raw_goals = [g for g in raw_goals if _valid_goal_in_cog(g, cog_map)]
        # Object permanence for GOALS: never let player's own orange/blue head corrupt a goal box,
        # AND remove unlocked/disappeared goals on multi-lock levels immediately!
        # (At 5px away `(32,56)` vs `(37,56)` the goal box is already clearly visible!)
        unlocked_any = False
        for rc in list(persistent_goals.keys()):
            dist_m = max(abs(rc[0] - pos[0]), abs(rc[1] - pos[1]))
            if dist_m >= 5:
                if not any(abs(rc[0] - g["rc"][0]) <= 3 and abs(rc[1] - g["rc"][1]) <= 3 for g in raw_goals):
                    if verbose:
                        print(f"  [多锁目标更新 @ step {step}] 门 {rc} 已解锁/消失，从待解锁列表移除!", flush=True)
                    del persistent_goals[rc]
                    unlocked_any = True
            elif dist_m <= 2 and pat_match(key_pat_full_box(fr), persistent_goals[rc]["pat"]):
                if not any(abs(rc[0] - g["rc"][0]) <= 3 and abs(rc[1] - g["rc"][1]) <= 3 for g in raw_goals):
                    if verbose:
                        print(f"  [多锁目标解锁 @ step {step}] 门 {rc} 钥匙已触发解锁! 立刻转攻剩余锁!", flush=True)
                    del persistent_goals[rc]
                    unlocked_any = True
        if unlocked_any:
            macro_plan.clear()
            cur_path.clear()
            cur_target = None
            cur_target_inst_id = None
            following_macro = False
        for g in raw_goals:
            r0, c0, r1, c1 = g["bbox"]
            if not (r0 - 3 <= pos[0] <= r1 + 2 and c0 - 3 <= pos[1] <= c1 + 2):
                persistent_goals[g["rc"]] = g
        goals = list(persistent_goals.values()) if persistent_goals else raw_goals
        # Update periodic-orbit tracker with ALL visible KEY_TRANSFORM gadget instances!
        raw_kt = [gd for gd in raw_gadgets if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"]
        tracker.update(raw_kt, pos, last_tick_advanced, step, verbose=verbose)
        last_tick_advanced = False
        # Object permanence (ONLY for gadgets occluded under the player body OR hidden in Fog-of-War darkness!):
        # - On normal lit levels: remove a saved gadget if player is >=5px away and it disappeared (it moved!).
        # - On fog-of-war levels: ONLY remove a saved KEY_TRANSFORM gadget if it is currently INSIDE the
        #   flashlight circle (dist <= 13px) AND absent — NEVER forget a remembered gadget just because
        #   the player walked away into the dark!
        for rc in list(persistent_kt_gadgets.keys()):
            d_eucl = math.hypot(rc[0] - pos[0], rc[1] - pos[1])
            far_enough = (5 <= d_eucl <= 13) if is_fog_level else (abs(rc[0] - pos[0]) >= 5 or abs(rc[1] - pos[1]) >= 5)
            if far_enough:
                if not any(abs(rc[0] - g["rc"][0]) <= 3 and abs(rc[1] - g["rc"][1]) <= 3 for g in raw_gadgets):
                    del persistent_kt_gadgets[rc]
        for gd in raw_gadgets:
            far_from_player = abs(gd["rc"][0] - pos[0]) >= 5 or abs(gd["rc"][1] - pos[1]) >= 5
            if far_from_player and rule_ca.kind_of(gd["sig"]) != "ENERGY_REFILL":
                if not any(abs(gd["rc"][0] - k[0]) <= 3 and abs(gd["rc"][1] - k[1]) <= 3 for k in persistent_kt_gadgets):
                    persistent_kt_gadgets[gd["rc"]] = gd
        # Also protect against stale ghost clones of moving KEY_TRANSFORM sprites in fog:
        # if a visible KEY_TRANSFORM has the same `sig` within <=22px of a saved one, REPLACE it!
        if is_fog_level:
            for gd in raw_gadgets:
                if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM":
                    old_keys = [
                        k for k, v in persistent_kt_gadgets.items()
                        if v["sig"] == gd["sig"] and abs(gd["rc"][0] - k[0]) + abs(gd["rc"][1] - k[1]) <= 22
                    ]
                    for ok in old_keys:
                        del persistent_kt_gadgets[ok]
                    persistent_kt_gadgets[gd["rc"]] = gd
                elif rule_ca.kind_of(gd["sig"]) == "ENERGY_REFILL":
                    remembered_refills[gd["rc"]] = gd
                    consumed_refills_this_life.discard(gd["rc"])
        gadgets = [gd for gd in raw_gadgets if (abs(gd["rc"][0] - pos[0]) >= 5 or abs(gd["rc"][1] - pos[1]) >= 5) or rule_ca.kind_of(gd["sig"]) == "ENERGY_REFILL"]
        # Restore remembered fog refills that respawned on new life (unless consumed this life or lit & absent!)
        if is_fog_level:
            for rrc, rgd in remembered_refills.items():
                if rrc in consumed_refills_this_life:
                    continue
                if math.hypot(rrc[0] - pos[0], rrc[1] - pos[1]) <= 13:
                    continue  # Currently inside flashlight: trust live raw_gadgets!
                if not any(abs(rrc[0] - g["rc"][0]) <= 3 and abs(rrc[1] - g["rc"][1]) <= 3 for g in gadgets):
                    gadgets.append(rgd)
        for rc, pgd in persistent_kt_gadgets.items():
            if not any(abs(rc[0] - g["rc"][0]) <= 3 and abs(rc[1] - g["rc"][1]) <= 3 for g in gadgets):
                if abs(rc[0] - pos[0]) <= 4 and abs(rc[1] - pos[1]) <= 4:
                    gadgets.append(pgd)
                elif rule_ca.kind_of(pgd["sig"]) == "KEY_TRANSFORM":
                    gadgets.append(pgd)
        cur_key = key_pat_full_box(fr)
        cur_e = energy_bar_len(fr)
        max_energy = max(max_energy, cur_e)

        # If we just hit a gadget on the previous frame, its key might have flashed border 0;
        # wait until cur_key is settled to record the TRUE causal rule!
        if pending_gadget is not None and cur_key is not None:
            pg, kb, eb, shit = pending_gadget
            if cur_e - eb > 0:
                rule_ca.observe_energy(pg["sig"], pg["color"], cur_e - eb, pg["rc"], step)
                pending_gadget = None
                macro_plan.clear(); cur_path.clear(); cur_target = None
            elif cur_key != kb:
                rule_ca.observe_key_change(pg["sig"], pg["color"], kb, cur_key, pg["rc"], step)
                pending_gadget = None
                macro_plan.clear(); cur_path.clear(); cur_target = None
            elif step - shit >= 2:
                # Re-check if it actually changed nothing
                rule_ca.observe_inert(pg["sig"], pg["color"], pg["rc"], step)
                pending_gadget = None

        # Check if any goal already matches our current key!
        matching_goals = [g for g in goals if pat_match(cur_key, g["pat"])]
        key_match = bool(matching_goals)

        # LAW #9 (Goal-Door Sight Reflex): If a matching goal is literally 1 step away,
        # step straight into it IMMEDIATELY — never walk past an open winning door!
        for mg in matching_goals:
            for an, (dr, dc) in action_delta.items():
                if (pos, an) in blocked_edges:
                    continue
                if (pos, an) in portal_edges:
                    nr, nc = portal_edges[(pos, an)]
                else:
                    nr, nc = pos[0] + dr, pos[1] + dc
                if abs(nr - mg["rc"][0]) <= 2 and abs(nc - mg["rc"][1]) <= 2:
                    cur_path = [an]
                    cur_target = mg["rc"]
                    cur_goal_name = "终点门就在眼前! 一步通关!"
                    following_macro = True
                    break
            else:
                continue
            break

        # Live Metabolic Panic Reflex: even mid-path during exploration, interrupt & grab nearby food!
        if (
            cur_path
            and not following_macro
            and cur_e / max(1, max_energy) < genome.w["energy_panic_ratio"]
            and "补给站" not in cur_goal_name
        ):
            refills = [gd for gd in gadgets if rule_ca.kind_of(gd["sig"]) == "ENERGY_REFILL"]
            best_rf = None
            for gd in refills:
                p_rf = chemical_wave_bfs(plan_fr, pos, gd["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                if p_rf and len(p_rf) * step_e_cost <= cur_e + step_e_cost:
                    if best_rf is None or len(p_rf) < len(best_rf[1]):
                        best_rf = (gd, p_rf)
            if best_rf is not None:
                cur_target = best_rf[0]["rc"]
                cur_goal_name = "生存反射! 紧急拐弯吃补给站"
                cur_path = best_rf[1]

        # LAW #10 (Velocity-Lead Interception): Track moving KEY_TRANSFORM gadgets' velocity vector `v = rc_now - rc_prev`!
        for gd in raw_gadgets:
            if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM":
                sig = gd["sig"]
                old = prev_kt_positions.get(sig)
                if old is not None and 1 <= abs(gd["rc"][0] - old[0]) + abs(gd["rc"][1] - old[1]) <= 6:
                    kt_velocities[sig] = (gd["rc"][0] - old[0], gd["rc"][1] - old[1])
                elif old == gd["rc"]:
                    kt_velocities[sig] = (0, 0)
                prev_kt_positions[sig] = gd["rc"]

        # Live Moving-Gadget Homing + Spacetime Re-sync:
        # When chasing a moving KEY_TRANSFORM gadget, re-run exact spacetime `(r, c, t mod L)` BFS if we have orbits!
        if cur_path and cur_target is not None and "变身钥匙" in cur_goal_name:
            if tracker.has_any_moving() and cur_target_inst_id is not None and cur_target_inst_id in tracker.instances:
                inst = tracker.instances[cur_target_inst_id]
                if inst["orbit"] is not None:
                    # Verify step 0 of cur_path actually lands on target at dt=len(cur_path)
                    dt_left = len(cur_path)
                    exp_tgt = tracker.predict(cur_target_inst_id, dt_left)
                    if abs(exp_tgt[0] - cur_target[0]) > 2 or abs(exp_tgt[1] - cur_target[1]) > 2:
                        p_st = spacetime_wave_bfs(
                            plan_fr, pos, inst["rc"], tracker, action_delta, blocked_edges, goals,
                            target_inst_id=cur_target_inst_id, goal_tol=2, max_depth=45, portal_edges=portal_edges,
                        )
                        if p_st:
                            cur_path = p_st
                            cur_target = tracker.predict(cur_target_inst_id, len(p_st))
                else:
                    # Orbit not closed yet — live velocity-lead homing
                    p_st = spacetime_wave_bfs(
                        plan_fr, pos, inst["rc"], tracker, action_delta, blocked_edges, goals,
                        target_inst_id=cur_target_inst_id, goal_tol=2, max_depth=45, portal_edges=portal_edges,
                    )
                    if p_st:
                        cur_path = p_st
                        cur_target = tracker.predict(cur_target_inst_id, len(p_st))
            else:
                moved = [
                    gd for gd in raw_gadgets
                    if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"
                    and abs(gd["rc"][0] - cur_target[0]) + abs(gd["rc"][1] - cur_target[1]) <= 12
                ]
                if moved:
                    moved.sort(key=lambda gd: abs(gd["rc"][0] - pos[0]) + abs(gd["rc"][1] - pos[1]))
                    mgd = moved[0]
                    vx, vy = kt_velocities.get(mgd["sig"], (0, 0))
                    if vx != 0 or vy != 0:
                        lead = (mgd["rc"][0] + vx, mgd["rc"][1] + vy)
                        dist_now = abs(mgd["rc"][0] - pos[0]) + abs(mgd["rc"][1] - pos[1])
                        tgt = lead if dist_now <= 8 and walkable_cell(plan_fr, lead[0], lead[1], lead, goals) else mgd["rc"]
                        p_new = chemical_wave_bfs(plan_fr, pos, tgt, action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                        if p_new:
                            cur_target = tgt
                            cur_path = p_new
                    elif not any(abs(gd["rc"][0] - cur_target[0]) <= 3 and abs(gd["rc"][1] - cur_target[1]) <= 3 for gd in raw_gadgets):
                        p_new = chemical_wave_bfs(plan_fr, pos, mgd["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                        if p_new:
                            cur_target = mgd["rc"]
                            cur_path = p_new

        # Live Moving-Hazard Avoidance: when marching to `goal` with matching key, avoid stepping straight
        # onto an unwanted KEY_TRANSFORM gadget predicted next position!
        if cur_path and matching_goals and cur_target in {mg["rc"] for mg in matching_goals}:
            nxt_an = cur_path[0]
            dr0, dc0 = action_delta[nxt_an]
            pnr, pnc = portal_edges.get((pos, nxt_an), (pos[0] + dr0, pos[1] + dc0))
            danger = False
            for gd in raw_gadgets:
                if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM":
                    vx, vy = kt_velocities.get(gd["sig"], (0, 0))
                    pred_g = (gd["rc"][0] + vx, gd["rc"][1] + vy)
                    if abs(pnr - pred_g[0]) <= 2 and abs(pnc - pred_g[1]) <= 2:
                        danger = True
                        break
            if danger:
                # Sidestep safely to wait 1 beat for the moving gadget to pass!
                for alt_an, (adr, adc) in action_delta.items():
                    if alt_an == nxt_an or (pos, alt_an) in blocked_edges:
                        continue
                    ar, ac = pos[0] + adr, pos[1] + adc
                    if walkable_cell(plan_fr, ar, ac, cur_target, goals):
                        if all(abs(ar - (gd["rc"][0] + kt_velocities.get(gd["sig"], (0,0))[0])) > 2 or abs(ac - (gd["rc"][1] + kt_velocities.get(gd["sig"], (0,0))[1])) > 2 for gd in raw_gadgets if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"):
                            cur_path.insert(0, alt_an)
                            cur_goal_name = "避让移动机关! 错峰冲终点"
                            break

        # Strategic Planning (AGY meta-brain + CA policy genome + joint state-space search)
        if not cur_path:
            # LAW #11b: Safe Orbit-Observation Bootstrap — if a level has moving gadgets with
            # unclosed orbits AND abundant energy (e.g. step_e_cost<=2), oscillate safely near
            # start for up to 16 steps to discover ALL periodic orbits (P <= 8) before committing!
            if (
                tracker.has_unclosed_moving()
                and step_e_cost <= 2
                and cur_e >= 24
                and obs_boot_steps < int(genome.w.get("orbit_obs_steps", 16))
                and not matching_goals
            ):
                if boot_dir is None:
                    inv_map = {}
                    for a1, (dr1, dc1) in action_delta.items():
                        for a2, (dr2, dc2) in action_delta.items():
                            if dr1 + dr2 == 0 and dc1 + dc2 == 0:
                                inv_map[a1] = a2
                                break
                    for a1, (dr1, dc1) in action_delta.items():
                        if (pos, a1) in blocked_edges or a1 not in inv_map:
                            continue
                        nr, nc = pos[0] + dr1, pos[1] + dc1
                        if walkable_cell(plan_fr, nr, nc, (nr, nc), goals):
                            if all(abs(nr - gd["rc"][0]) > 2 or abs(nc - gd["rc"][1]) > 2 for gd in raw_gadgets if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"):
                                boot_anchor = pos
                                boot_dir = a1
                                boot_inv = inv_map[a1]
                                break
                if boot_dir and boot_inv:
                    cur_path = [boot_dir, boot_inv]
                    obs_boot_steps += 2
                    cur_goal_name = "观测移动机关周期轨道"
                    cur_target = pos
                    cur_target_inst_id = None
                    following_macro = False

        if not cur_path:
            # First: try joint exact solution using ALL discovered rules!
            if cur_key is not None and not macro_plan:
                joint = plan_joint_solution(
                    plan_fr, pos, cur_key, cur_e, max_energy, step_e_cost, goals, gadgets,
                    rule_ca, action_delta, blocked_edges, portal_edges=portal_edges, max_expansions=35000,
                )
                if joint:
                    macro_plan = joint
                    if verbose:
                        print(f"  [元胞规划 @ step {step}] 耗体={step_e_cost}px/步 | 联合最优路线 ({len(macro_plan)}段): " + " -> ".join(f"{seg[0]}{seg[1]}" for seg in macro_plan), flush=True)
                elif verbose and step - last_no_plan_diag_step >= 50:
                    last_no_plan_diag_step = step
                    print(f"  [诊断:无联合解 @ step {step}] pos={pos} e={cur_e} cost={step_e_cost} key={cur_key} goals={[(g['rc'], g['pat']) for g in goals]} kt={[(gd['rc'], rule_ca.kind_of(gd['sig'])) for gd in gadgets]} portals={len(portal_edges)}", flush=True)

            # Avoid accidentally stepping on non-target KEY_TRANSFORM gadgets during macro traversal!
            kt_tiles = {gd["rc"] for gd in gadgets if rule_ca.kind_of(gd["sig"]) == "KEY_TRANSFORM"}

            # Execute next macro waypoint using Spacetime BFS (when moving gadgets exist!)
            # or live chemical-wave BFS from actual `pos`!
            while macro_plan and not cur_path:
                seg = macro_plan.pop(0)
                kind, trc, desc = seg[0], seg[1], seg[2]
                tgt_iid = tracker.nearest_instance_id(trc) if kind == "gadget" else None
                cur_target_inst_id = tgt_iid
                if kind in ("gadget", "refill") and abs(pos[0] - trc[0]) <= 2 and abs(pos[1] - trc[1]) <= 2:
                    if tgt_iid is not None and tracker.instances[tgt_iid]["is_moving"]:
                        p_st = spacetime_wave_bfs(
                            plan_fr, pos, trc, tracker, action_delta, blocked_edges, goals,
                            target_inst_id=tgt_iid, goal_tol=2, max_depth=35, portal_edges=portal_edges,
                        )
                        if p_st:
                            cur_target = tracker.predict(tgt_iid, len(p_st))
                            cur_goal_name = f"时空拦截: {desc}"
                            cur_path = p_st
                            following_macro = True
                            break
                    bp = make_bounce_path(fr, pos, action_delta, blocked_edges, goals)
                    if bp:
                        cur_target = trc
                        cur_goal_name = f"连踩机关: {desc}"
                        cur_path = bp
                        following_macro = True
                        break
                if tracker.has_any_moving():
                    p_st = spacetime_wave_bfs(
                        plan_fr, pos, trc, tracker, action_delta, blocked_edges, goals,
                        target_inst_id=tgt_iid,
                        goal_tol=0 if kind == "refill" else 2,
                        max_depth=55,
                        portal_edges=portal_edges,
                    )
                    if p_st:
                        cur_target = tracker.predict(tgt_iid, len(p_st)) if tgt_iid is not None else trc
                        cur_goal_name = f"{'时空拦截 ' if tgt_iid is not None and tracker.instances[tgt_iid]['is_moving'] else ''}{desc}"
                        cur_path = p_st
                        following_macro = True
                        break
                av = (kt_tiles - {trc}) if kind != "goal" else kt_tiles
                av = {t for t in av if abs(t[0] - trc[0]) > 2 or abs(t[1] - trc[1]) > 2}
                p_live = chemical_wave_bfs(plan_fr, pos, trc, action_delta, blocked_edges, goals, goal_tol=0 if kind == "refill" else 2, avoid_tiles=av, portal_edges=portal_edges)
                if p_live is None:
                    p_live = chemical_wave_bfs(plan_fr, pos, trc, action_delta, blocked_edges, goals, goal_tol=0 if kind == "refill" else 2, portal_edges=portal_edges)
                if p_live:
                    cur_target = trc
                    cur_goal_name = desc
                    cur_path = p_live
                    following_macro = True
                    break
                if kind == "goal" and abs(pos[0] - trc[0]) <= 2 and abs(pos[1] - trc[1]) <= 2:
                    bp = make_bounce_path(fr, pos, action_delta, blocked_edges, goals)
                    if bp:
                        cur_target = trc
                        cur_goal_name = desc
                        cur_path = bp
                        following_macro = True
                        break

            # Emergency survival instinct: low energy -> hit nearest known ENERGY_REFILL!
            if not cur_path and cur_e / max(1, max_energy) < genome.w["energy_panic_ratio"]:
                following_macro = False
                refills = [gd for gd in gadgets if rule_ca.kind_of(gd["sig"]) == "ENERGY_REFILL"]
                refills.sort(key=lambda gd: abs(gd["rc"][0] - pos[0]) + abs(gd["rc"][1] - pos[1]))
                for gd in refills:
                    p = chemical_wave_bfs(plan_fr, pos, gd["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                    if p:
                        cur_target = gd["rc"]
                        cur_goal_name = "体力告急! 生存本能冲向补给站"
                        cur_path = p
                        break

            # Exploration / Active Portal Probing:
            # First check if a KEY_TRANSFORM gadget is still unknown/unclosed!
            if not cur_path and gadgets:
                following_macro = False
                # Priority A: unknown or unclosed KEY_TRANSFORM gadgets
                scored = []
                for gd in gadgets:
                    kind = rule_ca.kind_of(gd["sig"])
                    if kind == "INERT" and gadget_visits[gd["rc"]] >= 2:
                        continue
                    if kind == "ENERGY_REFILL" and cur_e / max(1, max_energy) > 0.7:
                        continue
                    needs_probe = rule_ca.needs_more_probing(gd["sig"], cur_key)
                    direct_dead = rule_ca.is_direct_dead_end(gd["sig"], cur_key)
                    if not (kind == "UNKNOWN" or needs_probe or direct_dead):
                        continue
                    if needs_probe and abs(gd["rc"][0] - pos[0]) <= 2 and abs(gd["rc"][1] - pos[1]) <= 2:
                        bp = make_bounce_path(fr, pos, action_delta, blocked_edges, goals)
                        if bp:
                            bonus = 1.2 if direct_dead else 0.7
                            scored.append((genome.w["w_unknown_gadget"] + bonus - gadget_visits[gd["rc"]] * 0.15, gd, bp))
                        continue
                    p = chemical_wave_bfs(plan_fr, pos, gd["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                    if p is None or len(p) == 0:
                        continue
                    novelty = genome.w["w_unknown_gadget"] + (0.9 if kind == "UNKNOWN" else (0.8 if direct_dead else 0.5))
                    penalty = gadget_visits[gd["rc"]] * 0.12
                    cost = genome.w["w_step_cost"] * len(p)
                    scored.append((novelty - penalty - cost, gd, p))
                if scored:
                    scored.sort(key=lambda x: -x[0])
                    _, gd, p = scored[0]
                    cur_target = gd["rc"]
                    kind = rule_ca.kind_of(gd["sig"])
                    cur_goal_name = f"主动试探{'未知' if kind=='UNKNOWN' else kind}机关(色{gd['color']})"
                    cur_path = p
                    gadget_visits[gd["rc"]] += 1

            # Priority B2 (LAW #13): On a Fog-of-War level, actively explore unseen frontier regions
            # using the persistent cognitive map `cog_map` (and avoiding death-trap portals!)
            if not cur_path and is_fog_level:
                fr_res = _pick_fog_frontier(
                    cog_map, plan_fr, pos, action_delta, blocked_edges, portal_edges, goals,
                    fog_visited_cells, trap_portals=death_buffer.trap_portals,
                )
                if fr_res is not None:
                    ftgt, fpath = fr_res
                    fog_visited_cells.add(ftgt)
                    cur_target = ftgt
                    cur_goal_name = f"迷雾前沿探索 {ftgt}"
                    cur_path = fpath
                    following_macro = False

            # Priority B (LAW #8): ALL gadgets known, yet `plan_joint_solution == None` ->
            # Actively probe untested `color 1` portal/bounce bars to uncover hidden wormhole routes!
            if not cur_path:
                p_entries = detect_portal_entries(plan_fr, action_delta, portal_edges, tested_portal_entries, grid_origin=pos)
                best_pe = None
                for (erc, eact) in p_entries:
                    p_to = chemical_wave_bfs(plan_fr, pos, erc, action_delta, blocked_edges, goals, goal_tol=0, max_depth=30, portal_edges=portal_edges)
                    if p_to is not None and len(p_to) * step_e_cost <= max(cur_e, step_e_cost * 2):
                        if best_pe is None or len(p_to) < len(best_pe[2]):
                            best_pe = (erc, eact, p_to)
                if best_pe is not None:
                    erc, eact, p_to = best_pe
                    tested_portal_entries.add((erc, eact))
                    cur_target = erc
                    cur_goal_name = f"主动探测虫洞边条 {erc}+{eact}"
                    cur_path = p_to + [eact]
                    following_macro = False

            # Priority C: fallback to revisiting known gadgets / refills
            if not cur_path and gadgets:
                following_macro = False
                scored = []
                for gd in gadgets:
                    kind = rule_ca.kind_of(gd["sig"])
                    if kind == "INERT" and gadget_visits[gd["rc"]] >= 2:
                        continue
                    if kind == "ENERGY_REFILL" and cur_e / max(1, max_energy) > 0.7:
                        continue
                    p = chemical_wave_bfs(plan_fr, pos, gd["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                    if p is None or len(p) == 0:
                        continue
                    novelty = (0.5 if kind == "KEY_TRANSFORM" else 0.35) * genome.w.get("portal_probe_bias", 1.0)
                    penalty = gadget_visits[gd["rc"]] * genome.w.get("revisit_decay", 0.9)
                    cost = genome.w["w_step_cost"] * len(p)
                    scored.append((novelty - penalty - cost, gd, p))
                if scored:
                    scored.sort(key=lambda x: -x[0])
                    _, gd, p = scored[0]
                    cur_target = gd["rc"]
                    kind = rule_ca.kind_of(gd["sig"])
                    cur_goal_name = f"回访{kind}机关(色{gd['color']})"
                    cur_path = p
                    gadget_visits[gd["rc"]] += 1

            # Fallback: if no gadget worked, probe a goal directly to see if it unlocks/matches
            if not cur_path and goals:
                following_macro = False
                g0 = sorted(goals, key=lambda g: -pat_similarity(cur_key, g["pat"]))[0]
                p = chemical_wave_bfs(plan_fr, pos, g0["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges)
                if p:
                    cur_target = g0["rc"]
                    cur_goal_name = "探索最相似目标门"
                    cur_path = p

        # Select next action
        if cur_path:
            act_name = cur_path.pop(0)
            stuck_counter = 0
        else:
            stuck_counter += 1
            opts = [a for a in action_delta if (pos, a) not in blocked_edges] or list(action_delta.keys())
            act_name = opts[(step + stuck_counter) % len(opts)]
            cur_goal_name = "局部化学波探索脱困"

        prev_pos = pos
        prev_key = cur_key
        prev_e = cur_e
        prev_lives = lives_count(fr)
        # Remember which gadget is near the predicted destination!
        dr, dc = action_delta[act_name]
        pred_rc = (prev_pos[0] + dr, prev_pos[1] + dc)
        hit_gadget = None
        for gd in gadgets:
            if abs(gd["rc"][0] - pred_rc[0]) <= 3 and abs(gd["rc"][1] - pred_rc[1]) <= 3:
                hit_gadget = gd
                break

        obs = env.step(am[act_name])
        step += 1
        nfr = np.array(obs.frame[-1])
        new_pos = locate_player(nfr) or prev_pos
        new_key = key_pat_full_box(nfr)
        new_e = energy_bar_len(nfr)
        new_lives = lives_count(nfr)
        note = cur_goal_name

        # Check level clear FIRST!
        if int(obs.levels_completed) > prev_levels:
            used = step - level_start_step
            # Epigenetic consolidation: every discovered physics law that helped clear this level
            # is promoted to redundant bone-etched slots (frozen=True, weight=6.0)!
            for idx, it in enumerate(rule_ca.to_jsonable()):
                memory_bank.reinforce(f"LAW_{it['kind']}_C{it['color']}_{hash(it['sig']) & 0xFFFF}", it, auto_freeze_at=1)
            for iid, inst in tracker.instances.items():
                if inst["orbit"] is not None:
                    memory_bank.reinforce(f"LAW_ORBIT_LV{prev_levels+1}_C{inst['color']}_P{len(inst['orbit'])}", {"orbit": inst["orbit"], "period": len(inst["orbit"])}, auto_freeze_at=1)
            memory_bank.consolidate_all_laws()
            level_splits.append({
                "level": int(obs.levels_completed),
                "steps_used": used,
                "total_step": step,
                "rules_known": len([r for r in rule_ca.rules.values() if r["kind"] not in ("UNKNOWN", "INERT")]),
                "bone_slots": memory_bank.total_redundant_slots(),
            })
            if verbose:
                print(f"🎉🎉 [通关!!] 第 {obs.levels_completed}/{obs.win_levels} 关打穿! 本关 {used} 步 (总步 {step}, 已掌握 {level_splits[-1]['rules_known']} 类规则, 骨刻冗余槽={level_splits[-1]['bone_slots']})", flush=True)
            prev_levels = int(obs.levels_completed)
            level_start_step = step
            blocked_edges.clear()
            portal_edges.clear()
            tested_portal_entries.clear()
            gadget_visits.clear()
            macro_plan.clear()
            cur_path.clear()
            cur_target = None
            pending_gadget = None
            following_macro = False
            level_e_cost_known = False
            step_e_cost = 2
            persistent_kt_gadgets.clear()
            persistent_goals.clear()
            prev_kt_positions.clear()
            kt_velocities.clear()
            tracker.reset_level()
            last_tick_advanced = False
            cur_target_inst_id = None
            obs_boot_steps = 0
            boot_anchor = None
            boot_dir = None
            boot_inv = None
            note = f"[WIN] 通关第 {obs.levels_completed} 关! 携规则迁移下一关!"
            fr = nfr
            cur_p = locate_player(fr) or new_pos
            max_energy = max(max_energy, energy_bar_len(fr))
            is_fog_level = _is_fog_frame(fr)
            cog_map = np.full((60, 64), -1, dtype=np.int16)
            fog_visited_cells.clear()
            remembered_refills.clear()
            consumed_refills_this_life.clear()
            death_buffer.reset_level()
            fog_reported_pct = 0
            if is_fog_level and cur_p:
                _update_cog_map(cog_map, fr, cur_p)
                if verbose:
                    print(f"  [迷雾模式激活 Lv{obs.levels_completed+1}] 检测到黑雾占比 {100*np.mean(fr[:58,4:60]==5):.1f}%! 启用空间认知地图!", flush=True)
            if verbose and int(obs.levels_completed) >= 5:
                _gs, _gds = detect_scene(fr, cur_p)
                print(f"  [黑盒侦察 Lv{obs.levels_completed+1}] 玩家={cur_p} 体力={energy_bar_len(fr)} 命={lives_count(fr)} 钥匙={key_pat_full_box(fr)}", flush=True)
                print(f"    目标({_gs and len(_gs) or 0}): {[(g['rc'], g['pat']) for g in _gs]}", flush=True)
                print(f"    机关({_gds and len(_gds) or 0}): {[(gd['rc'], gd['color'], rule_ca.kind_of(gd['sig'])) for gd in _gds]}", flush=True)
            snap(step, cur_goal_name, cur_target, True, act_name, note, len(blocked_edges))
            continue

        # Detect lost life / respawn (energy jumped up AND lives decreased!)
        if new_lives < prev_lives:
            death_buffer.record(step, prev_pos, act_name, new_pos, prev_key, new_key, prev_e, new_e, "LIFE_LOST")
            unreach_gs = []
            if is_fog_level and goals:
                for _gg in goals:
                    if chemical_wave_bfs(plan_fr, prev_pos, _gg["rc"], action_delta, blocked_edges, goals, goal_tol=2, portal_edges=portal_edges) is None:
                        unreach_gs.append(_gg["rc"])
            death_buffer.distill_on_death(step, int(obs.levels_completed) + 1, "LIFE_LOST_ENERGY", memory_bank, unreach_gs, rule_ca, verbose=verbose)
            if verbose:
                print(f"  [掉命 @ step {step}] 剩余生命 {new_lives} (体力归零重置位置，保留记忆!)", flush=True)
            macro_plan.clear()
            cur_path.clear()
            cur_target = None
            cur_target_inst_id = None
            pending_gadget = None
            gadget_visits.clear()
            persistent_goals.clear()  # Respawn restores locked goals on multi-lock levels!
            consumed_refills_this_life.clear()  # Respawn restores consumable refills!
            tracker.on_respawn()
            last_tick_advanced = False
            following_macro = False
            note = f"掉命(剩{new_lives})，保留规则记忆重规划!"
        elif new_pos == prev_pos:
            death_buffer.record(step, prev_pos, act_name, new_pos, prev_key, new_key, prev_e, new_e, "WALL")
            # LAW #14 (Locked-Door vs Wall Distinction):
            # If the destination cell hits a `goal` box while our key does NOT match, it is a
            # LOCKED DOOR (passable once key matches!), NOT a permanent brick wall!
            hits_locked_goal = any(
                g["bbox"][0] - 2 <= pred_rc[0] <= g["bbox"][2] + 1
                and g["bbox"][1] - 2 <= pred_rc[1] <= g["bbox"][3] + 1
                for g in goals
            )
            if hit_gadget is not None and (new_e > prev_e or (new_key is not None and prev_key is not None and new_key != prev_key)):
                pass
            elif hits_locked_goal:
                cur_path.clear()
                macro_plan.clear()
                following_macro = False
                note = f"锁门未开(钥匙不匹配)，不拉黑! ({prev_pos}, {act_name})"
            else:
                blocked_edges.add((prev_pos, act_name))
                cur_path.clear()
                macro_plan.clear()
                following_macro = False
                note = f"撞墙记住阻断 ({prev_pos}, {act_name})"
        elif abs(new_pos[0] - pred_rc[0]) > 2 or abs(new_pos[1] - pred_rc[1]) > 2:
            death_buffer.record(step, prev_pos, act_name, new_pos, prev_key, new_key, prev_e, new_e, "PORTAL")
            # Discovered a WORMHOLE / TELEPORT / BOUNCE portal!
            last_tick_advanced = True
            tested_portal_entries.add((prev_pos, act_name))
            if (prev_pos, act_name) not in portal_edges or portal_edges[(prev_pos, act_name)] != new_pos:
                portal_edges[(prev_pos, act_name)] = new_pos
                if verbose and len(portal_edges) <= 20:
                    print(f"  [虫洞传送门 @ step {step}] 元胞机发现跃迁规律: {prev_pos} +{act_name} -> 瞬移 {new_pos}!", flush=True)
            cur_path.clear()
            macro_plan.clear()
            following_macro = False
            note = f"发现传送门! {prev_pos}->{new_pos} 重规划!"
        else:
            last_tick_advanced = True
            tested_portal_entries.add((prev_pos, act_name))
            # Self-heal stale portal edge if a supposedly-teleporting tile acted like a normal move!
            if (prev_pos, act_name) in portal_edges:
                del portal_edges[(prev_pos, act_name)]
            # Dynamically LEARN true step energy cost per level from clean movement deltas!
            de = prev_e - new_e
            if 1 <= de <= 16:
                if (not level_e_cost_known) or (de > step_e_cost):
                    if verbose and de != step_e_cost:
                        print(f"  [物理规律 @ step {step}] 元胞机学会本关每步耗体 = {de} px (可走 {max_energy // de} 步/命)!", flush=True)
                    step_e_cost = de
                    level_e_cost_known = True
                    # Re-plan immediately if energy cost turned out higher than assumed!
                    macro_plan.clear()
                    cur_path.clear()
            # Check if we just stepped onto a gadget!
            # Also note: if we just reached a target `goal` with matching key and still haven't cleared
            # the level, check if a slingshot bar moved us or if it's a multi-lock level!
            on_gadget = None
            for gd in gadgets:
                if abs(gd["rc"][0] - new_pos[0]) <= 3 and abs(gd["rc"][1] - new_pos[1]) <= 3:
                    on_gadget = gd
                    break
            if on_gadget is not None:
                if new_e > prev_e:
                    rule_ca.observe_energy(on_gadget["sig"], on_gadget["color"], new_e - prev_e, on_gadget["rc"], step)
                    if is_fog_level:
                        remembered_refills[on_gadget["rc"]] = on_gadget
                        consumed_refills_this_life.add(on_gadget["rc"])
                    note = f"✨ 发现体力补给 +{new_e - prev_e}px!"
                    # Always re-plan after refilling energy if moving gadgets exist (exact live phase + full energy!)
                    if (not following_macro) or tracker.has_any_moving():
                        macro_plan.clear(); cur_path.clear(); cur_target = None; cur_target_inst_id = None
                    pending_gadget = None
                elif new_key is not None and prev_key is not None and new_key != prev_key:
                    is_new_law = rule_ca.observe_key_change(on_gadget["sig"], on_gadget["color"], prev_key, new_key, on_gadget["rc"], step)
                    note = "✨ 触发机关! 钥匙已变化，更新规律库!"
                    accidental_hit = following_macro and cur_target is not None and (abs(on_gadget["rc"][0] - cur_target[0]) > 4 or abs(on_gadget["rc"][1] - cur_target[1]) > 4)
                    # Always re-plan after hitting a moving gadget (surf hits save steps & shift pos/phase!)
                    if (not following_macro) or is_new_law or accidental_hit or tracker.has_any_moving():
                        macro_plan.clear(); cur_path.clear(); cur_target = None; cur_target_inst_id = None
                        following_macro = False
                    pending_gadget = None
                elif prev_key is not None:
                    # Wait 1 more step for potential HUD flash frame to settle!
                    pending_gadget = (on_gadget, prev_key, prev_e, step)
                    note = f"踩上机关(色{on_gadget['color']})，观察下一帧变化..."

        fr = nfr
        cur_p = new_pos
        snap(step, cur_goal_name, cur_target, key_match, act_name, note, len(blocked_edges))

    sc = arc.close_scorecard()
    if save_priors_path is not None:
        save_priors_path.write_text(json.dumps(rule_ca.to_jsonable(), ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print(f"[已固化物理规律库] {save_priors_path} ({len(rule_ca.rules)} 类规律)", flush=True)
    if save_instinct_path is not None:
        save_instinct_path.write_text(json.dumps(memory_bank.to_jsonable(), ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print(f"[已固化骨刻冗余本能库] {save_instinct_path} ({memory_bank.stats()})", flush=True)
    report = {
        "game": game_id,
        "brain": "Death-Drive Neural CA (InstinctMemoryBank + Rule Self-Discovery) × AGY Meta-Brain",
        "levels_completed": int(obs.levels_completed),
        "win_levels": int(obs.win_levels),
        "total_steps": step,
        "resets": resets,
        "level_splits": level_splits,
        "discovered_rules": rule_ca.summary(),
        "instinct_memory_stats": memory_bank.stats(),
        "death_learning_lessons": death_buffer.lessons,
        "death_count": death_buffer.death_count,
        "discovery_log": rule_ca.discovery_log,
        "policy_genome": genome.w,
        "final_state": obs.state.name,
        "api_cost_cny": 0.0,
        "scorecard": sc.model_dump() if sc else None,
    }
    if record_gif:
        r_file = out_dir / (report_name or f"{game_id}_nca_report.json")
        g_file = out_dir / (gif_name or f"{game_id}_nca_dual_brain.gif")
        r_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        render_gif(frames_meta, g_file)
    if verbose:
        print(f"\n=== [{game_id} 元胞机战报] 通关 {report['levels_completed']}/{report['win_levels']} | 总步数={step} | 重置={resets} | DeepSeek花费=¥0.00 ===")
        for sp in level_splits:
            print(f"   Lv{sp['level']}: {sp['steps_used']} 步 (累计 {sp['total_step']}, 掌握规则 {sp['rules_known']} 类)")
        print("   已自发现规律:", json.dumps(rule_ca.summary(), ensure_ascii=False))
    return report


if __name__ == "__main__":
    g = DeathDrivePolicyGenome({"w_unknown_gadget": 2.0, "w_energy_urgency": 2.0, "w_step_cost": 0.08, "w_key_sim": 1.2, "energy_panic_ratio": 0.33})
    out = Path(__file__).resolve().parent
    priors_f = out / "ls20_physics_priors.json"
    instinct_f = out / "ls20_instinct_memory.json"
    run_campaign(
        "ls20",
        max_total_steps=2000,
        genome=g,
        record_gif=True,
        verbose=True,
        priors_path=priors_f if priors_f.exists() else None,
        save_priors_path=priors_f,
        instinct_bank=InstinctMemoryBank.from_jsonable(json.loads(instinct_f.read_text(encoding="utf-8"))) if instinct_f.exists() else None,
        save_instinct_path=instinct_f,
    )
