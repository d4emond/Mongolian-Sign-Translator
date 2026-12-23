"""One blob of hand pixels -> palm, wrist, fingers and shape numbers. Geometry only.

1. The palm is the largest circle that fits inside the blob (distance transform).
2. A forearm is found among the parts that stick out of the palm: it reaches the frame edge, is long,
   or is wide and hangs down. The blob is cut at the wrist, where the outline is narrowest.
3. What still sticks out is fingers. Fingers held together count by their width.
4. Finger names are the assignment that best fits typical finger directions and lengths.
All lengths are in palm radii, so distance to the camera does not matter.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from ..skeleton import FINGER_NAMES
from .types import SIGNATURE_BINS, HandGeometry

MIN_PALM_PX = 5.0  # smaller palms carry no readable shape
ARM_START = 1.6  # parts beyond this many palm radii may be a forearm
FINGER_START = 1.38
FINGER_MIN_REACH = 1.62  # a finger tip is at least this far from the palm centre
SINGLE_WIDTH = 0.74  # wider parts are several fingers side by side
FINGER_WIDTH = 0.47
BACKWARD = -0.45  # cosine: parts pointing further back than this belong to the wrist
# Typical direction from the palm centre (degrees from the axis, thumb side positive) and tip distance.
TIP_ANGLE = {"thumb": 64.0, "index": 20.0, "middle": 4.0, "ring": -11.0, "pinky": -30.0}
TIP_REACH = {"thumb": 2.25, "index": 3.05, "middle": 3.25, "ring": 3.0, "pinky": 2.5}
UNUSUAL = {("index",): -8.0, ("thumb",): -4.0, ("index", "middle"): -6.0, ("index", "middle", "ring"): -4.0}
SIDE_PENALTY = 30.0  # degrees: how much evidence it takes to overrule the expected thumb side


@dataclass
class Outline:
    """A blob with its forearm removed, cropped to its surroundings. Positions are pixels in the crop."""

    mask: np.ndarray
    origin: np.ndarray  # (2,) x, y where the crop starts in the processed frame
    frame: tuple[int, int]  # height and width of the processed frame
    center: np.ndarray
    radius: float
    wrist: np.ndarray
    axis: np.ndarray
    has_arm: bool

    @property
    def position(self) -> np.ndarray:
        """Palm centre in pixels of the processed frame."""
        return np.asarray(self.center + self.origin)

    def paste(self, canvas: np.ndarray) -> None:
        """Add this hand's pixels to a full-size mask."""
        x, y = int(self.origin[0]), int(self.origin[1])
        h, w = self.mask.shape
        canvas[y : y + h, x : x + w] |= self.mask


@dataclass
class _Part:
    dx: np.ndarray  # offsets of its pixels from the palm centre
    dy: np.ndarray
    reach: float  # farthest distance from the palm centre, in palm radii
    width: float  # average width, in palm radii
    direction: np.ndarray


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return np.asarray(max(contours, key=cv2.contourArea)).reshape(-1, 2)


def _offsets(shape: tuple[int, ...], x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(shape[1], dtype=np.float32) - np.float32(x)
    ys = np.arange(shape[0], dtype=np.float32) - np.float32(y)
    return np.broadcast_to(xs, shape[:2]), np.broadcast_to(ys[:, None], shape[:2])


def _polar(shape: tuple[int, ...], center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx, dy = _offsets(shape, float(center[0]), float(center[1]))
    return dx, dy, np.sqrt(dx * dx + dy * dy)


def palm_circle(mask: np.ndarray, edge: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Centre and radius of the largest inscribed circle, preferring the end away from the frame edge
    (a bare forearm enters from the edge and can be nearly as wide as the palm)."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    depth = np.asarray(cv2.distanceTransform(padded, cv2.DIST_L2, 5))[1:-1, 1:-1]
    score = depth
    if edge is not None:
        ys, xs = np.nonzero(edge & (mask > 0))
        if len(xs) > 3:
            away = _polar(mask.shape, np.array([xs.mean(), ys.mean()]))[2] * (mask > 0)
            score = depth * (0.92 + 0.16 * away / max(float(away.max()), 1.0))
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    radius = float(depth[y, x])
    near = _polar(mask.shape, np.array([x, y]))[2] < 0.5 * radius
    ys, xs = np.nonzero((depth >= 0.96 * radius) & near)
    return np.array([xs.mean(), ys.mean()]), radius


def _find_arm(mask: np.ndarray, center: np.ndarray, radius: float, edge: np.ndarray) -> np.ndarray | None:
    """Direction of the forearm from the palm centre, or None if no part looks like one."""
    dx, dy, dist = _polar(mask.shape, center)
    outer = ((mask > 0) & (dist > ARM_START * radius)).astype(np.uint8)
    count, labels = cv2.connectedComponents(outer)
    best: tuple[float, np.ndarray] | None = None
    for i in range(1, count):
        part = labels == i
        if part.sum() < 0.12 * radius * radius:
            continue
        ring = part & (dist < (ARM_START + 0.25) * radius)
        if not ring.any():
            continue
        direction = np.array([dx[ring].mean(), dy[ring].mean()])
        direction /= np.linalg.norm(direction) or 1.0
        width = float(ring.sum()) / (0.25 * radius * radius)
        score = 0.7 * float(direction[1])  # arms usually come from below
        score += 2.0 if np.count_nonzero(part & edge) > 0.5 * radius else 0.0  # and enter the frame
        score += 1.2 if dist[part].max() > 3.7 * radius else 0.0
        score += 0.5 if 0.75 <= width <= 1.9 else (-1.0 if width < 0.65 else 0.0)
        if best is None or score > best[0]:
            best = (score, direction)
    return best[1] if best is not None and best[0] >= 0.9 else None


def _find_wrist(mask: np.ndarray, center: np.ndarray, radius: float, arm: np.ndarray) -> np.ndarray:
    """Walk down the forearm and stop where the outline first gets as narrow as it is going to be."""
    side = np.array([-arm[1], arm[0]])
    offsets = np.arange(-2.0 * radius, 2.0 * radius + 1)
    zero = int(np.argmin(np.abs(offsets)))
    steps = np.linspace(0.95, 2.0, 24)
    widths, middles = [], []
    h, w = mask.shape
    for step in steps:
        line = center + arm * step * radius + offsets[:, None] * side
        xs, ys = np.round(line[:, 0]).astype(int), np.round(line[:, 1]).astype(int)
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        hit = np.zeros(len(offsets), bool)
        hit[inside] = mask[ys[inside], xs[inside]] > 0
        if not hit.any():
            break
        start = zero if hit[zero] else int(np.flatnonzero(hit)[np.argmin(np.abs(np.flatnonzero(hit) - zero))])
        lo = hi = start
        while lo > 0 and hit[lo - 1]:
            lo -= 1
        while hi < len(hit) - 1 and hit[hi + 1]:
            hi += 1
        widths.append(hi - lo + 1)
        middles.append(center + arm * step * radius + side * (offsets[lo] + offsets[hi]) / 2)
    if not widths:
        return np.asarray(center + arm * 1.2 * radius)
    narrow = min(widths)
    first = next(i for i, width in enumerate(widths) if width <= 1.1 * narrow)
    return np.asarray(middles[first])


def outline(mask: np.ndarray) -> Outline | None:
    """Palm, wrist and hand axis of one blob, with any forearm cut away."""
    frame = (mask.shape[0], mask.shape[1])
    x0, y0, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return None
    mask = mask[y0 : y0 + h, x0 : x0 + w]
    edge = np.zeros(mask.shape, bool)  # crop pixels that lie on the edge of the whole frame
    edge[:, 0], edge[:, -1] = x0 == 0, x0 + w == frame[1]
    edge[0] |= y0 == 0
    edge[-1] |= y0 + h == frame[0]
    center, radius = palm_circle(mask, edge)
    if radius < MIN_PALM_PX:
        return None
    # No finger reaches 5 palm radii, so whatever continues past that is an arm: treat it like a frame edge.
    lo = np.maximum(np.floor(center - 5 * radius).astype(int), 0)
    hi = np.minimum(np.ceil(center + 5 * radius).astype(int) + 1, [w, h])
    mask, edge = mask[lo[1] : hi[1], lo[0] : hi[0]].copy(), edge[lo[1] : hi[1], lo[0] : hi[0]].copy()
    edge[:, 0] |= lo[0] > 0
    edge[0] |= lo[1] > 0
    edge[:, -1] |= hi[0] < w
    edge[-1] |= hi[1] < h
    center = center - lo
    origin = np.array([x0, y0]) + lo
    arm = _find_arm(mask, center, radius, edge)
    if arm is not None:
        wrist = _find_wrist(mask, center, radius, arm)
        dx, dy = _offsets(mask.shape, *wrist)
        hand = ((mask > 0) & (dx * arm[0] + dy * arm[1] <= 0)).astype(np.uint8)
        _count, labels = cv2.connectedComponents(hand)
        label = labels[round(float(center[1])), round(float(center[0]))]
        cut = np.asarray((labels == label).astype(np.uint8) * 255) if label else mask
        axis = center - wrist
        length = float(np.linalg.norm(axis))
        axis = axis / length if length > 1e-6 else -arm
        return Outline(cut, origin, frame, center, radius, wrist, axis, True)

    axis = _axis_without_arm(mask, center, radius)
    back = 1.25 * radius
    h, w = mask.shape
    while back > 0.8 * radius:  # stay on the hand: the sleeve may start right at the palm
        x, y = np.round(center - axis * back).astype(int)
        if 0 <= x < w and 0 <= y < h and mask[y, x]:
            break
        back -= 1.0
    return Outline(mask, origin, frame, center, radius, center - axis * back, axis, False)


def _axis_without_arm(mask: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    parts = _parts(mask, center, radius)
    if parts:
        axis = np.sum([p.direction for p in parts], axis=0)
        length = float(np.linalg.norm(axis))
        if length > 1e-6:
            return np.asarray(axis / length)
    ys, xs = np.nonzero(mask)
    spread = np.cov(np.vstack([xs, ys]).astype(np.float64)) if len(xs) > 2 else np.eye(2)
    values, vectors = np.linalg.eigh(spread)
    if values[1] < 1.35 * max(values[0], 1e-9):
        return np.array([0.0, -1.0])  # a round blob has no direction: assume fingers up
    axis = vectors[:, 1]
    return np.asarray(axis if axis[1] < 0 else -axis)


# ---------------------------------------------------------------- fingers


def _parts(
    mask: np.ndarray, center: np.ndarray, radius: float, axis: np.ndarray | None = None
) -> list[_Part]:
    """Everything that sticks out of the palm, split wherever it separates into several tips."""
    dx, dy, dist = _polar(mask.shape, center)
    region = (mask > 0) & (dist > FINGER_START * radius)
    if axis is not None:
        region &= dx * axis[0] + dy * axis[1] > BACKWARD * dist
    out: list[_Part] = []

    def visit(area: np.ndarray, xs: np.ndarray, ys: np.ndarray, away: np.ndarray, start: float) -> None:
        reach = float(away[area].max()) / radius
        level = start + 0.22
        while level < reach - 0.25:
            pieces = _pieces(area & (away > level * radius), away, (level + 0.25) * radius)
            if len(pieces) > 1:
                for piece, box in pieces:
                    visit(piece, xs[box], ys[box], away[box], level)
                return
            level += 0.22
        length = max(reach - start, 0.1)
        width = float(np.count_nonzero(area)) / (length * radius * radius)
        tip = area & (away >= (reach - 0.1) * radius)
        direction = np.array([xs[tip].mean(), ys[tip].mean()], dtype=np.float64)
        direction /= np.linalg.norm(direction) or 1.0
        out.append(_Part(xs[area], ys[area], reach, width, direction))

    for piece, box in _pieces(region, dist, FINGER_MIN_REACH * radius):
        if np.count_nonzero(piece) >= 0.05 * radius * radius:
            visit(piece, dx[box], dy[box], dist[box], FINGER_START)
    return out


def _pieces(
    area: np.ndarray, dist: np.ndarray, min_reach: float
) -> list[tuple[np.ndarray, tuple[slice, slice]]]:
    """Connected pieces that reach far enough from the palm, each cropped to its own box."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(area.astype(np.uint8))
    out = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        box = (slice(y, y + h), slice(x, x + w))
        piece = labels[box] == i
        if dist[box][piece].max() >= min_reach:
            out.append((piece, box))
    return out


def _tips(part: _Part, center: np.ndarray, radius: float) -> list[tuple[np.ndarray, float]]:
    """(tip position, reach) per finger in this part. A wide part is cut into equal strips."""
    fingers = 1 if part.width < SINGLE_WIDTH else int(np.clip(round(part.width / FINGER_WIDTH), 2, 4))
    if fingers == 1:
        return [(center + part.direction * part.reach * radius, part.reach)]
    xs, ys = part.dx, part.dy
    along = xs * part.direction[0] + ys * part.direction[1]
    across = -xs * part.direction[1] + ys * part.direction[0]
    limits = np.linspace(across.min(), across.max() + 1e-6, fingers + 1)
    out = []
    for lo, hi in itertools.pairwise(limits):
        strip = np.flatnonzero((across >= lo) & (across < hi))
        if len(strip) == 0:
            continue
        top = strip[along[strip] >= along[strip].max() - 0.1 * radius]
        tip = np.array([xs[top].mean(), ys[top].mean()])
        out.append((center + tip, float(np.linalg.norm(tip)) / radius))
    return out


def name_fingers(
    tips: list[tuple[np.ndarray, float]], center: np.ndarray, axis: np.ndarray, thumb_side: int
) -> tuple[list[int], list[str], int]:
    """Order of the tips from thumb to little finger, their names, and the thumb side that fits best.

    `thumb_side` is the expected side: 1 = clockwise of the axis on screen, -1 = the other way.
    """
    if not tips:
        return [], [], thumb_side
    angles = []
    for tip, _reach in tips:
        d = tip - center
        angles.append(float(np.degrees(np.arctan2(axis[0] * d[1] - axis[1] * d[0], float(axis @ d)))))
    best: tuple[float, list[int], list[str], int] | None = None
    for side in (thumb_side, -thumb_side):
        order = sorted(range(len(tips)), key=lambda i: -side * angles[i])
        for names in itertools.combinations(FINGER_NAMES, min(len(tips), 5)):
            cost = UNUSUAL.get(names, 0.0) + (SIDE_PENALTY if side != thumb_side else 0.0)
            for i, name in zip(order, names, strict=False):
                cost += abs(side * angles[i] - TIP_ANGLE[name]) + 8.0 * abs(tips[i][1] - TIP_REACH[name])
            if best is None or cost < best[0] - 1e-9:
                best = (cost, order[:5], list(names), side)
    assert best is not None
    return best[1], best[2], best[3]


def valleys(contour: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Deep convexity-defect points: the gaps between spread fingers."""
    if len(contour) < 5:
        return np.zeros((0, 2))
    points = contour.astype(np.int32).reshape(-1, 1, 2)
    try:
        hull = cv2.convexHull(points, returnPoints=False)
        hull = np.sort(hull, axis=0)[::-1]  # must be monotonous for convexityDefects
        defects = cv2.convexityDefects(points, hull)
    except cv2.error:  # self-touching outlines have no defined defects
        return np.zeros((0, 2))
    if defects is None:
        return np.zeros((0, 2))
    out = []
    for start, end, far, depth in np.asarray(defects).reshape(-1, 4):
        if depth / 256.0 < 0.35 * radius:
            continue
        a, b, f = contour[start].astype(float), contour[end].astype(float), contour[far].astype(float)
        u, v = a - f, b - f
        cosine = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-9)
        if cosine > -0.17 and np.linalg.norm(f - center) < 2.4 * radius:  # opening below 100 degrees
            out.append(f)
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def signature(contour: np.ndarray, center: np.ndarray, radius: float, axis: np.ndarray) -> np.ndarray:
    """Farthest outline distance in each of SIGNATURE_BINS directions, clockwise from the axis."""
    d = contour.astype(np.float64) - center
    angle = np.arctan2(axis[0] * d[:, 1] - axis[1] * d[:, 0], d @ axis)
    step = 2 * np.pi / SIGNATURE_BINS
    bins = np.round(angle / step).astype(int) % SIGNATURE_BINS
    out = np.full(SIGNATURE_BINS, np.nan)
    reach = np.hypot(d[:, 0], d[:, 1]) / radius
    for i in range(SIGNATURE_BINS):
        if (bins == i).any():
            out[i] = reach[bins == i].max()
    missing = np.isnan(out)
    if missing.all():
        return np.zeros(SIGNATURE_BINS)
    if missing.any():
        index = np.arange(SIGNATURE_BINS)
        out[missing] = np.interp(index[missing], index[~missing], out[~missing], period=SIGNATURE_BINS)
    return np.asarray(np.clip(out, 0, 5))


def measure(shape: Outline, thumb_side: int = 1) -> tuple[HandGeometry, int] | None:
    """Full geometry of an outline, and the thumb side it shows (1 = clockwise of the axis)."""
    contour = largest_contour(shape.mask)
    if contour is None or len(contour) < 8:
        return None
    h, w = shape.frame
    size = np.array([w, h], dtype=np.float64)
    center, radius, axis = shape.center, shape.radius, shape.axis
    tips = [t for part in _parts(shape.mask, center, radius, axis) for t in _tips(part, center, radius)]
    tips = sorted(tips, key=lambda t: -t[1])[:5]
    order, names, side = name_fingers(tips, center, axis, thumb_side)
    extension = np.zeros(5)
    for i, name in zip(order, names, strict=True):
        full = TIP_REACH[name] - 1.0
        extension[FINGER_NAMES.index(name)] = float(np.clip((tips[i][1] - 1.0) / full, 0, 1))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    area = float(cv2.contourArea(contour))
    (_c, (side_a, side_b), _angle) = cv2.minAreaRect(contour)
    points = np.array([tips[i][0] for i in order], dtype=np.float64).reshape(-1, 2)
    placed = contour + shape.origin
    on_edge = (placed <= 0).any(axis=1) | (placed[:, 0] >= w - 1) | (placed[:, 1] >= h - 1)
    geometry = HandGeometry(
        contour=placed / size,
        area=float(np.count_nonzero(shape.mask)) / (w * h),
        palm_center=(center + shape.origin) / size,
        palm_radius=radius / h,
        wrist=(shape.wrist + shape.origin) / size,
        axis=axis,
        fingertips=(points + shape.origin) / size,
        finger_names=names,
        extension=extension,
        valleys=(valleys(contour, center, radius) + shape.origin) / size,
        solidity=area / hull_area if hull_area > 0 else 0.0,
        elongation=max(side_a, side_b) / max(min(side_a, side_b), 1.0),
        signature=signature(contour, center, radius, axis),
        touches_edge=bool(on_edge.any()),
    )
    return geometry, side
