"""Support-aware pallet packing with footprint minimization and a 3D view.

Install: python -m pip install "streamlit>=1.50,<2" "plotly>=6,<7" pandas
Run:     python -m streamlit run app.py
"""

from __future__ import annotations

import colorsys
import csv
import html
import io
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


EPS = 1e-7
MAX_COMPACTION_PASSES = 12
PACKING_REVISION = "compact-footprint-2"

PALETTE = (
    "#4C78A8", "#F28E2B", "#59A14F", "#E15759", "#B279A2",
    "#76B7B2", "#EDC948", "#FF9DA7", "#9C755F", "#79706E",
)

DEFAULT_ROWS = [
    {
        "Box Name / SKU": "Carton A",
        "Length (x)": 12.0,
        "Width (y)": 14.0,
        "Height (z)": 20.0,
        "Quantity": 12,
        "Color": PALETTE[0],
        "Allow Rotation": True,
    },
    {
        "Box Name / SKU": "Carton B",
        "Length (x)": 15.0,
        "Width (y)": 16.0,
        "Height (z)": 18.0,
        "Quantity": 4,
        "Color": PALETTE[1],
        "Allow Rotation": True,
    },
]


@dataclass(frozen=True)
class BoxType:
    sku: str
    length: float
    width: float
    height: float
    quantity: int
    color: str
    allow_rotation: bool = True

    @property
    def volume(self):
        return self.length * self.width * self.height

    def orientations(self):
        if self.allow_rotation and abs(self.length - self.width) > EPS:
            return (
                (self.length, self.width),
                (self.width, self.length),
            )
        return ((self.length, self.width),)


@dataclass(frozen=True)
class Placement:
    sequence: int
    type_index: int
    instance: int
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float

    @property
    def top(self):
        return self.z + self.height

    @property
    def volume(self):
        return self.length * self.width * self.height


@dataclass
class PackingResult:
    pallet: tuple
    box_types: tuple
    placements: list
    remaining: tuple
    strategy: str
    strategies_tried: int
    elapsed: float

    @property
    def stack_height(self):
        return max((box.top for box in self.placements), default=0.0)

    @property
    def footprint(self):
        return footprint_dimensions(self.placements)

    @property
    def footprint_area(self):
        return math.prod(self.footprint)

    @property
    def center_of_gravity(self):
        """Volume-weighted box centers, assuming equal carton density."""
        volume = math.fsum(box.volume for box in self.placements)

        if not volume:
            return None

        return tuple(
            math.fsum(
                box.volume * (getattr(box, axis) + getattr(box, size) / 2)
                for box in self.placements
            ) / volume
            for axis, size in (("x", "length"), ("y", "width"), ("z", "height"))
        )


def auto_color(index):
    if index < len(PALETTE):
        return PALETTE[index]

    rgb = colorsys.hsv_to_rgb(
        (index * 0.61803398875) % 1.0, 0.60, 0.85
    )
    return "#" + "".join(f"{round(channel * 255):02X}" for channel in rgb)


def is_blank(value):
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or bool(pd.isna(value))
    )


def parse_box_types(table):
    result = []
    errors = []
    seen = set()

    required = (
        "Box Name / SKU",
        "Length (x)",
        "Width (y)",
        "Height (z)",
        "Quantity",
    )

    for row_number, row in enumerate(table.to_dict("records"), start=1):
        if all(is_blank(row.get(key)) for key in required):
            continue

        prefix = f"Row {row_number}"

        if is_blank(row.get("Box Name / SKU")):
            errors.append(f"{prefix}: enter a Box Name / SKU.")
            continue

        sku = str(row["Box Name / SKU"]).strip()

        if sku.casefold() in seen:
            errors.append(f"{prefix}: SKU '{sku}' must be unique.")
            continue

        seen.add(sku.casefold())

        try:
            dimensions = tuple(float(row[key]) for key in required[1:4])
            quantity_number = float(row["Quantity"])

            if not all(math.isfinite(n) and n >= 0.01 for n in dimensions):
                raise ValueError

            if (
                not math.isfinite(quantity_number)
                or quantity_number < 0
                or not quantity_number.is_integer()
            ):
                raise ValueError

        except (TypeError, ValueError, KeyError, OverflowError):
            errors.append(
                f"{prefix}: dimensions must be at least 0.01 inches; "
                "quantity must be a nonnegative integer."
            )
            continue

        raw_color = row.get("Color")
        color = (
            auto_color(row_number - 1)
            if is_blank(raw_color)
            else str(raw_color).strip()
        )

        if color.lower() == "auto":
            color = auto_color(row_number - 1)

        if not re.fullmatch(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})", color):
            errors.append(
                f"{prefix}: Color must be #RGB, #RRGGBB, 'auto', or blank."
            )
            continue

        if len(color) == 4:
            color = "#" + "".join(character * 2 for character in color[1:])

        rotation = row.get("Allow Rotation")
        allow_rotation = True if is_blank(rotation) else bool(rotation)

        result.append(
            BoxType(
                sku,
                *dimensions,
                int(quantity_number),
                color,
                allow_rotation,
            )
        )

    return tuple(result), errors


def coordinate_candidates(values, upper):
    return sorted({
        round(min(upper, max(0.0, value)), 8)
        for value in values
        if -EPS <= value <= upper + EPS
    })


def fully_supported(x, y, length, width, supports):
    """Check full footprint coverage by coplanar supporting top faces.

    Top faces at one elevation have disjoint interiors because the
    placed boxes never overlap. Their clipped areas can be summed.
    """
    covered = 0.0

    for sx0, sy0, sx1, sy1 in supports:
        dx = max(0.0, min(x + length, sx1) - max(x, sx0))
        dy = max(0.0, min(y + width, sy1) - max(y, sy0))
        covered += dx * dy

    return covered >= length * width - EPS * max(1.0, length + width)


def merge_open_intervals(intervals):
    """Preserve touching endpoints so exact-width gaps remain usable."""
    merged = []

    for left, right in sorted(intervals):
        if merged and left < merged[-1][1] - EPS:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], right),
            )
        else:
            merged.append((left, right))

    return merged


def find_on_surface(
    pallet_length,
    pallet_width,
    length,
    width,
    supports,
    obstacles,
    scan_y_first,
):
    if (
        not supports
        or length > pallet_length + EPS
        or width > pallet_width + EPS
    ):
        return None

    # Transpose X/Y to try a different row-filling direction.
    if not scan_y_first:
        transposed = [
            Placement(
                box.sequence,
                box.type_index,
                box.instance,
                box.y,
                box.x,
                box.z,
                box.width,
                box.length,
                box.height,
            )
            for box in obstacles
        ]

        result = find_on_surface(
            pallet_width,
            pallet_length,
            width,
            length,
            [(y0, x0, y1, x1) for x0, y0, x1, y1 in supports],
            transposed,
            True,
        )

        return None if result is None else (result[1], result[0])

    x_events = [0.0, pallet_length - length]
    y_events = [0.0, pallet_width - width]

    for x0, y0, x1, y1 in supports:
        x_events.extend((x0, x1, x0 - length, x1 - length))
        y_events.extend((y0, y1, y0 - width, y1 - width))

    for box in obstacles:
        x_events.extend((box.x + box.length, box.x - length))
        y_events.extend((box.y + box.width, box.y - width))

    xs = coordinate_candidates(x_events, pallet_length - length)
    ys = coordinate_candidates(y_events, pallet_width - width)

    for y in ys:
        relevant_supports = [
            support
            for support in supports
            if support[1] < y + width - EPS
            and support[3] > y + EPS
        ]

        if not relevant_supports:
            continue

        forbidden = merge_open_intervals([
            (box.x - length, box.x + box.length)
            for box in obstacles
            if box.y < y + width - EPS
            and box.y + box.width > y + EPS
        ])

        interval = 0

        for x in xs:
            while (
                interval < len(forbidden)
                and forbidden[interval][1] <= x + EPS
            ):
                interval += 1

            if (
                interval < len(forbidden)
                and forbidden[interval][0] < x - EPS
            ):
                continue

            if fully_supported(x, y, length, width, relevant_supports):
                return x, y

    return None


def find_placement(box_type, pallet, placed, scan_y_first, stack_first=False):
    pallet_length, pallet_width, max_height = pallet

    levels = {
        0.0: [(0.0, 0.0, pallet_length, pallet_width)]
    }

    for box in placed:
        top = round(box.top, 8)

        if top + box_type.height <= max_height + EPS:
            levels.setdefault(top, []).append((
                box.x,
                box.y,
                box.x + box.length,
                box.y + box.width,
            ))

    for z, supports in sorted(levels.items(), reverse=stack_first):
        if z + box_type.height > max_height + EPS:
            continue

        obstacles = [
            box
            for box in placed
            if box.z < z + box_type.height - EPS
            and box.top > z + EPS
        ]

        options = []

        for length, width in box_type.orientations():
            anchor = find_on_surface(
                pallet_length,
                pallet_width,
                length,
                width,
                supports,
                obstacles,
                scan_y_first,
            )

            if anchor is None:
                continue

            x, y = anchor

            capacity = (
                math.floor((pallet_length - x + EPS) / length)
                * math.floor((pallet_width - y + EPS) / width)
            )

            score = (
                ((y, x) if scan_y_first else (x, y))
                + (-capacity, width if scan_y_first else length)
            )

            options.append((score, (x, y, z, length, width)))

        if options:
            return min(options, key=lambda item: item[0])[1]

    return None


def pack_once(pallet, box_types, order, scan_y_first, stack_first=False):
    placements = []
    remaining = [box.quantity for box in box_types]
    active = [index for index in order if remaining[index] > 0]

    while active:
        before = len(placements)
        deferred = []

        for index in active:
            box_type = box_types[index]

            while remaining[index]:
                position = find_placement(
                    box_type, pallet, placements, scan_y_first, stack_first
                )

                if position is None:
                    deferred.append(index)
                    break

                x, y, z, length, width = position

                placements.append(Placement(
                    sequence=len(placements) + 1,
                    type_index=index,
                    instance=box_type.quantity - remaining[index] + 1,
                    x=x,
                    y=y,
                    z=z,
                    length=length,
                    width=width,
                    height=box_type.height,
                ))

                remaining[index] -= 1

        if len(placements) == before:
            break

        # New boxes may create support for previously failed types.
        active = deferred

    return placements, tuple(remaining)


def boxes_overlap(first, second):
    """Face contact is allowed; overlapping interiors are not."""
    return all(
        getattr(first, axis) < getattr(second, axis) + getattr(second, size) - EPS
        and getattr(first, axis) + getattr(first, size) > getattr(second, axis) + EPS
        for axis, size in (("x", "length"), ("y", "width"), ("z", "height"))
    )


def top_face(box):
    return (box.x, box.y, box.x + box.length, box.y + box.width)


def footprint_dimensions(placements):
    if not placements:
        return 0.0, 0.0

    return (
        max(box.x + box.length for box in placements)
        - min(box.x for box in placements),
        max(box.y + box.width for box in placements)
        - min(box.y for box in placements),
    )


def packing_key(placements):
    """Keep all cartons and a low stack, then minimize the occupied footprint."""
    length, width = footprint_dimensions(placements)
    return (
        len(placements),
        round(math.fsum(box.volume for box in placements), 8),
        -round(max((box.top for box in placements), default=0.0), 8),
        -round(length * width, 8),
        -round(length + width, 8),
    )


def support_components(placements):
    """Join every supporting carton to the cartons that depend on it."""
    neighbors = [set() for _ in placements]

    for index, box in enumerate(placements):
        for other_index in range(index):
            other = placements[other_index]
            if (
                (abs(box.z - other.top) <= EPS
                 or abs(other.z - box.top) <= EPS)
                and box.x < other.x + other.length - EPS
                and box.x + box.length > other.x + EPS
                and box.y < other.y + other.width - EPS
                and box.y + box.width > other.y + EPS
            ):
                neighbors[index].add(other_index)
                neighbors[other_index].add(index)

    unseen = set(range(len(placements)))
    groups = []

    while unseen:
        start = min(unseen)
        unseen.remove(start)
        group = {start}
        pending = [start]

        while pending:
            adjacent = neighbors[pending.pop()] & unseen
            unseen.difference_update(adjacent)
            group.update(adjacent)
            pending.extend(sorted(adjacent))

        groups.append(frozenset(group))

    return groups


def compact_placements(pallet, placements, max_passes=MAX_COMPACTION_PASSES):
    """Close gaps by sliding complete supported stacks, then center the load.

    All cartons connected through supporting faces move together. Their support
    geometry is unchanged, including cartons bridging several lower cartons.
    Collision distances account for the whole swept path of every group member.
    """
    if not isinstance(max_passes, int) or max_passes < 1:
        raise ValueError("Compaction passes must be a positive integer.")

    original = list(placements)
    if not original:
        return []

    groups = support_components(original)
    best = original
    passes = min(max_passes, 3) if len(groups) > 80 else max_passes
    directions = ((-1, -1), (-1, 1), (1, -1), (1, 1))

    for x_direction, y_direction in directions:
        for axes in (("x", "y"), ("y", "x")):
            placed = list(original)

            for _ in range(passes):
                moved = False

                for axis in axes:
                    dimension = 0 if axis == "x" else 1
                    size = "length" if axis == "x" else "width"
                    other_axis, other_size = (
                        ("y", "width") if axis == "x" else ("x", "length")
                    )
                    direction = x_direction if axis == "x" else y_direction

                    ordered = sorted(
                        groups,
                        key=lambda group: (
                            min(getattr(placed[i], axis) for i in group)
                            if direction < 0 else
                            -max(getattr(placed[i], axis) + getattr(placed[i], size)
                                 for i in group)
                        ),
                    )

                    for group in ordered:
                        distance = (
                            min(getattr(placed[i], axis) for i in group)
                            if direction < 0 else
                            pallet[dimension] - max(
                                getattr(placed[i], axis) + getattr(placed[i], size)
                                for i in group
                            )
                        )

                        for index in sorted(group):
                            box = placed[index]
                            origin = getattr(box, axis)
                            end = origin + getattr(box, size)

                            for other_index, other in enumerate(placed):
                                if other_index in group:
                                    continue
                                if (
                                    other.z >= box.top - EPS
                                    or other.top <= box.z + EPS
                                    or getattr(other, other_axis)
                                    >= getattr(box, other_axis) + getattr(box, other_size) - EPS
                                    or getattr(other, other_axis) + getattr(other, other_size)
                                    <= getattr(box, other_axis) + EPS
                                ):
                                    continue

                                near = getattr(other, axis)
                                far = near + getattr(other, size)
                                if direction < 0 and far <= origin + EPS:
                                    distance = min(distance, origin - far)
                                elif direction > 0 and near >= end - EPS:
                                    distance = min(distance, near - end)

                        if distance > EPS:
                            for index in sorted(group):
                                box = placed[index]
                                placed[index] = replace(
                                    box,
                                    **{axis: getattr(box, axis) + direction * distance},
                                )
                            moved = True

                if not moved:
                    break

            if packing_key(placed) > packing_key(best):
                best = placed

    # Translate the whole arrangement once; never pull its halves apart again.
    length, width = footprint_dimensions(best)
    dx = (pallet[0] - length) / 2 - min(box.x for box in best)
    dy = (pallet[1] - width) / 2 - min(box.y for box in best)

    return [
        replace(box, sequence=sequence, x=box.x + dx, y=box.y + dy)
        for sequence, box in enumerate(
            sorted(best, key=lambda box: (box.z, box.sequence)), start=1
        )
    ]


def boundary_candidates(limit, box_types, placements, axis):
    """Bounded sums of carton edges provide useful smaller packing boundaries."""
    values = {0.0}
    for box in box_types:
        if not box.quantity:
            continue

        sizes = {orientation[axis] for orientation in box.orientations()}
        for _ in range(min(box.quantity, int((limit + EPS) / min(sizes)), 32)):
            values.update({
                round(value + size, 8)
                for value in tuple(values)
                for size in sizes
                if value + size <= limit + EPS
            })
            if len(values) > 512:
                ordered = sorted(values)
                values = {
                    ordered[round(index * (len(ordered) - 1) / 511)]
                    for index in range(512)
                }

    ordered = sorted(value for value in values if value > EPS)
    if len(ordered) > 72:
        ordered = [
            ordered[round(index * (len(ordered) - 1) / 71)]
            for index in range(72)
        ]

    coordinate, size = ("x", "length") if axis == 0 else ("y", "width")
    edges = [getattr(box, coordinate) + getattr(box, size) for box in placements]
    return coordinate_candidates([limit, *ordered, *edges], limit)


def optimize_footprint(
    pallet, box_types, configurations, placements, remaining, strategy,
    strategy_count, progress=None,
):
    """Repack inside smaller rectangles without increasing the current height."""
    if not placements:
        return placements, remaining, strategy, 0

    best = placements
    best_remaining = remaining
    best_strategy = strategy
    best_key = packing_key(best)
    refinements = list(configurations)
    signatures = {(order, scan) for _, order, scan in refinements}

    for name, order, scan in configurations:
        if (order, not scan) not in signatures:
            refinements.append((name + " / alternate rows", order, not scan))
            signatures.add((order, not scan))

    height = max(box.top for box in best)
    minimum_area = math.fsum(box.volume for box in best) / height
    original_area = math.prod(footprint_dimensions(best))
    xs = boundary_candidates(pallet[0], box_types, best, 0)
    ys = boundary_candidates(pallet[1], box_types, best, 1)

    windows = sorted(
        (
            (length, width)
            for length in xs for width in ys
            if minimum_area - EPS <= length * width < original_area - EPS
        ),
        key=lambda item: (round(math.prod(item), 8), sum(item), item),
    )

    window_limit = {1: 24, 4: 96, 8: 256}[strategy_count]
    seconds = {1: 3.0, 4: 8.0, 8: 16.0}[strategy_count]

    if len(best) > 100:
        window_limit = min(window_limit, 24)

    started = time.perf_counter()
    trials = 0

    for window_index, (length, width) in enumerate(windows[:window_limit]):
        if time.perf_counter() - started >= seconds:
            break

        height = max(box.top for box in best)
        area = length * width

        if (
            area >= math.prod(footprint_dimensions(best)) - EPS
            or area * height + EPS < math.fsum(box.volume for box in best)
        ):
            continue

        for name, order, scan_y_first in refinements:
            for stack_first in (True, False):
                if time.perf_counter() - started >= seconds:
                    break

                candidate, candidate_remaining = pack_once(
                    (length, width, height), box_types, order, scan_y_first,
                    stack_first=stack_first,
                )

                trials += 1
                key = packing_key(candidate)

                if key > best_key:
                    best = candidate
                    best_remaining = candidate_remaining
                    best_key = key
                    best_strategy = (
                        f"{name} / {'stack columns' if stack_first else 'layers'}"
                        f" / {length:g} × {width:g} in"
                    )

        if progress:
            progress(
                0.25 + 0.65 * (window_index + 1) / min(len(windows), window_limit),
                "Repacking into a smaller footprint…",
            )

    return best, best_remaining, best_strategy, trials


def solve_packing(pallet, box_types, strategy_count=4, progress=None):
    if len(pallet) != 3 or not all(
        math.isfinite(dimension) and dimension >= 0.01
        for dimension in pallet
    ):
        raise ValueError(
            "Pallet dimensions must be finite and at least 0.01 inches."
        )

    if strategy_count not in (1, 4, 8):
        raise ValueError("strategy_count must be 1, 4, or 8.")

    for box in box_types:
        if (
            not all(
                math.isfinite(dimension) and dimension >= 0.01
                for dimension in (box.length, box.width, box.height)
            )
            or not isinstance(box.quantity, int)
            or box.quantity < 0
        ):
            raise ValueError("Invalid box dimensions or quantity.")

    started = time.perf_counter()

    strategies = [
        (
            "Largest volume / Y rows",
            lambda box: (-box.volume, -box.height),
            True,
        ),
        (
            "Largest footprint / X rows",
            lambda box: (-box.length * box.width, -box.height),
            False,
        ),
        (
            "Tallest first / Y rows",
            lambda box: (-box.height, -box.volume),
            True,
        ),
        (
            "Smallest volume / X rows",
            lambda box: (box.volume, box.height),
            False,
        ),
        (
            "Largest volume / X rows",
            lambda box: (-box.volume, -box.height),
            False,
        ),
        (
            "Largest footprint / Y rows",
            lambda box: (-box.length * box.width, -box.height),
            True,
        ),
        (
            "Shortest first / Y rows",
            lambda box: (box.height, box.volume),
            True,
        ),
        (
            "Smallest footprint / X rows",
            lambda box: (box.length * box.width, box.height),
            False,
        ),
    ]

    best_key = packing_key([])
    best_placements = []
    best_remaining = tuple(box.quantity for box in box_types)
    best_strategy = ""
    configurations = []
    seen_configurations = set()
    trials = 0

    for attempt, (name, sort_key, scan_y_first) in enumerate(
        strategies[:strategy_count], start=1
    ):
        order = tuple(sorted(
            range(len(box_types)),
            key=lambda index: (sort_key(box_types[index]), index),
        ))

        signature = (order, scan_y_first)

        if signature not in seen_configurations:
            seen_configurations.add(signature)
            configurations.append((name, order, scan_y_first))

            for stack_first in (False, True):
                placed, remaining = pack_once(
                    pallet, box_types, order, scan_y_first,
                    stack_first=stack_first,
                )

                trials += 1
                key = packing_key(placed)

                if key > best_key:
                    best_key = key
                    best_placements = placed
                    best_remaining = remaining
                    best_strategy = (
                        f"{name} / {'stack columns' if stack_first else 'layers'}"
                    )

        if progress:
            progress(
                0.25 * attempt / strategy_count,
                f"Packing strategy {attempt} of {strategy_count}",
            )

    best_placements, best_remaining, best_strategy, extra_trials = optimize_footprint(
        pallet, box_types, configurations, best_placements, best_remaining,
        best_strategy, strategy_count, progress,
    )
    trials += extra_trials

    if progress:
        progress(0.95, "Closing gaps between supported stacks and centering the load…")

    best_placements = compact_placements(pallet, best_placements)

    if progress:
        progress(1.0, "Packing and footprint optimization complete")

    return PackingResult(
        pallet=pallet,
        box_types=box_types,
        placements=best_placements,
        remaining=best_remaining,
        strategy=best_strategy,
        strategies_tried=trials,
        elapsed=time.perf_counter() - started,
    )


TRIANGLES = (
    (0, 2, 1), (0, 3, 2),
    (4, 5, 6), (4, 6, 7),
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
)

EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def cuboid_vertices(x, y, z, length, width, height):
    return (
        [
            x, x + length, x + length, x,
            x, x + length, x + length, x,
        ],
        [
            y, y, y + width, y + width,
            y, y, y + width, y + width,
        ],
        [
            z, z, z, z,
            z + height, z + height, z + height, z + height,
        ],
    )


def add_cuboid(
    figure,
    x,
    y,
    z,
    length,
    width,
    height,
    color,
    tooltip,
    name,
    legendgroup,
    showlegend=False,
    edge_color="#26313D",
):
    vx, vy, vz = cuboid_vertices(x, y, z, length, width, height)

    figure.add_trace(go.Mesh3d(
        x=vx,
        y=vy,
        z=vz,
        i=[triangle[0] for triangle in TRIANGLES],
        j=[triangle[1] for triangle in TRIANGLES],
        k=[triangle[2] for triangle in TRIANGLES],
        color=color,
        opacity=1.0,
        flatshading=True,
        lighting=dict(
            ambient=0.65,
            diffuse=0.80,
            specular=0.12,
            roughness=0.85,
        ),
        lightposition=dict(x=150, y=-150, z=250),
        text=[tooltip] * 8,
        hovertemplate="%{text}<extra></extra>",
        name=name,
        legendgroup=legendgroup,
        showlegend=showlegend,
    ))

    ex, ey, ez = [], [], []

    for start, end in EDGES:
        ex.extend((vx[start], vx[end], None))
        ey.extend((vy[start], vy[end], None))
        ez.extend((vz[start], vz[end], None))

    figure.add_trace(go.Scatter3d(
        x=ex,
        y=ey,
        z=ez,
        mode="lines",
        line=dict(color=edge_color, width=3),
        hoverinfo="skip",
        showlegend=False,
        legendgroup=legendgroup,
        name=name + " edges",
    ))


def build_figure(result, show_envelope=True):
    figure = go.Figure()
    pallet_length, pallet_width, max_height = result.pallet

    thickness = min(
        4.0, max(0.25, min(pallet_length, pallet_width) * 0.06)
    )

    add_cuboid(
        figure,
        0, 0, -thickness,
        pallet_length, pallet_width, thickness,
        "#BE9569",
        "<b>Pallet</b><br>Top surface: z = 0 in",
        "Pallet",
        "pallet",
        edge_color="#745237",
    )

    seam_x, seam_y, seam_z = [], [], []

    for index in range(1, 6):
        y = pallet_width * index / 6
        seam_x.extend((0, pallet_length, None))
        seam_y.extend((y, y, None))
        seam_z.extend((0.002, 0.002, None))

    figure.add_trace(go.Scatter3d(
        x=seam_x,
        y=seam_y,
        z=seam_z,
        mode="lines",
        line=dict(color="#967047", width=2),
        hoverinfo="skip",
        showlegend=False,
        name="Wood seams",
    ))

    if show_envelope:
        vx, vy, vz = cuboid_vertices(
            0, 0, 0, pallet_length, pallet_width, max_height
        )

        ex, ey, ez = [], [], []

        for start, end in EDGES:
            ex.extend((vx[start], vx[end], None))
            ey.extend((vy[start], vy[end], None))
            ez.extend((vz[start], vz[end], None))

        figure.add_trace(go.Scatter3d(
            x=ex,
            y=ey,
            z=ez,
            mode="lines",
            line=dict(color="#94A3B8", width=2, dash="dash"),
            hoverinfo="skip",
            showlegend=False,
            name="Original packing boundary",
        ))

    seen_types = set()

    for box in result.placements:
        box_type = result.box_types[box.type_index]
        rotated = abs(box.length - box_type.length) > EPS

        tooltip = (
            f"<b>{html.escape(box_type.sku)}</b>"
            f" · box {box.instance}<br>"
            f"Placed dimensions: {box.length:g} × "
            f"{box.width:g} × {box.height:g} in<br>"
            f"Original dimensions: {box_type.length:g} × "
            f"{box_type.width:g} × {box_type.height:g} in<br>"
            f"Packed (x, y, z): "
            f"({box.x:g}, {box.y:g}, {box.z:g}) in<br>"
            f"X/Y rotation: {'90°' if rotated else '0°'}<br>"
            f"Placement sequence: {box.sequence}"
        )

        add_cuboid(
            figure,
            box.x, box.y, box.z,
            box.length, box.width, box.height,
            box_type.color,
            tooltip,
            html.escape(box_type.sku),
            f"type-{box.type_index}",
            showlegend=box.type_index not in seen_types,
        )

        seen_types.add(box.type_index)

    center = result.center_of_gravity

    if center is not None:
        figure.add_trace(go.Scatter3d(
            x=[center[0]],
            y=[center[1]],
            z=[center[2]],
            mode="markers",
            marker=dict(color="#C026D3", size=7, symbol="diamond"),
            name="Center of gravity (equal density)",
            legendgroup="center-of-gravity",
            hovertemplate=(
                "<b>Center of gravity · equal density</b><br>"
                "X: %{x:.2f} in<br>Y: %{y:.2f} in<br>Z: %{z:.2f} in"
                "<extra></extra>"
            ),
        ))

    axis = dict(
        showbackground=True,
        backgroundcolor="#F8FAFC",
        gridcolor="#DDE4EC",
        zerolinecolor="#94A3B8",
        showspikes=False,
        autorange=True,
    )

    figure.update_layout(
        height=690,
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#334155"),
        legend=dict(
            orientation="h",
            x=0,
            y=1.04,
            groupclick="togglegroup",
            itemclick="toggle",
        ),
        scene=dict(
            xaxis=dict(axis, title="X · inches"),
            yaxis=dict(axis, title="Y · inches"),
            zaxis=dict(axis, title="Z · inches"),
            aspectmode="data",
            dragmode="turntable",
            camera=dict(eye=dict(x=1.6, y=-1.8, z=1.35)),
        ),
        uirevision=f"{result.pallet}-{result.elapsed}",
    )

    return figure


def add_exploded_view_slider(figure, result):
    """Update existing traces in the browser without Streamlit reruns."""
    trace_indices = [
        index
        for index, trace in enumerate(figure.data)
        if (trace.legendgroup or "").startswith("type-")
    ]

    if not trace_indices:
        return figure

    # Each box has a mesh trace followed by an edge trace.
    offsets = []

    for box in result.placements:
        offset = (
            box.x + box.length / 2 - result.pallet[0] / 2,
            box.y + box.width / 2 - result.pallet[1] / 2,
            box.z + box.height / 2,
        )
        offsets.extend((offset, offset))

    if len(trace_indices) != len(offsets):
        raise ValueError("Expected one mesh and one edge trace per box.")

    axes = ("x", "y", "z")

    originals = [
        {
            axis: list(figure.data[index][axis])
            for axis in axes
        }
        for index in trace_indices
    ]

    steps = []

    for step in range(21):
        factor = step / 20.0

        update = {
            axis: [
                [
                    None
                    if value is None
                    else value + factor * offset[dimension]
                    for value in original[axis]
                ]
                for original, offset in zip(originals, offsets)
            ]
            for dimension, axis in enumerate(axes)
        }

        steps.append(dict(
            method="restyle",
            args=[update, trace_indices],
            label=f"{factor:g}",
            value=f"{factor:.2f}",
        ))

    # Reserve space for the entire expansion range.
    # Fixed bounds prevent autoranging from changing apparent zoom.
    for axis in axes:
        values = [
            value
            for trace in figure.data
            for value in trace[axis]
            if value is not None
        ]

        values.extend(
            value
            for coordinates in steps[-1]["args"][0][axis]
            for value in coordinates
            if value is not None
        )

        lower, upper = min(values), max(values)
        padding = max(0.5, (upper - lower) * 0.04)

        figure.update_scenes(**{
            f"{axis}axis": dict(
                range=[lower - padding, upper + padding],
                autorange=False,
            )
        })

    figure.update_layout(
        height=760,
        margin=dict(l=0, r=0, t=30, b=110),
        sliders=[dict(
            active=0,
            x=0.05,
            len=0.90,
            y=0,
            pad=dict(t=45, b=10),
            currentvalue=dict(
                prefix="Expansion Factor (Exploded View): ",
                font=dict(size=14),
            ),
            steps=steps,
        )],
    )

    return figure


def placement_records(result):
    return [
        {
            "Sequence": box.sequence,
            "SKU": result.box_types[box.type_index].sku,
            "Instance": box.instance,
            "X": box.x,
            "Y": box.y,
            "Z": box.z,
            "Length": box.length,
            "Width": box.width,
            "Height": box.height,
            "Rotated 90°": (
                abs(
                    box.length
                    - result.box_types[box.type_index].length
                ) > EPS
            ),
        }
        for box in result.placements
    ]


def records_csv(records):
    buffer = io.StringIO(newline="")

    if records:
        writer = csv.DictWriter(
            buffer, fieldnames=list(records[0])
        )
        writer.writeheader()

        for record in records:
            # Protect user-entered text from spreadsheet formula execution.
            safe_record = {
                key: (
                    "'" + value
                    if isinstance(value, str)
                    and value.lstrip().startswith(("=", "+", "-", "@"))
                    else value
                )
                for key, value in record.items()
            }
            writer.writerow(safe_record)

    return buffer.getvalue()


def unplaced_reason(box, pallet):
    if box.height > pallet[2] + EPS:
        return "Box height exceeds max stack height."

    if not any(
        length <= pallet[0] + EPS and width <= pallet[1] + EPS
        for length, width in box.orientations()
    ):
        return (
            "Footprint exceeds pallet dimensions "
            "in every allowed orientation."
        )

    return (
        "No collision-free, fully supported position "
        "found by this heuristic."
    )


def main():
    st.set_page_config(
        page_title="3D Pallet Packer",
        page_icon="📦",
        layout="wide",
    )

    st.title("3D Pallet Packer")
    st.caption(
        "Plan a pallet, inspect every layer, and export placement "
        "coordinates. All measurements are in inches."
    )

    with st.sidebar:
        st.header("Packing inputs")

        with st.form("packing_inputs"):
            pallet_length = st.number_input(
                "Pallet Length (X)",
                min_value=0.01,
                value=48.0,
                step=1.0,
                format="%.2f",
            )

            pallet_width = st.number_input(
                "Pallet Width (Y)",
                min_value=0.01,
                value=40.0,
                step=1.0,
                format="%.2f",
            )

            max_height = st.number_input(
                "Max Stack Height (Z)",
                min_value=0.01,
                value=60.0,
                step=1.0,
                format="%.2f",
                help=(
                    "Usable height above the pallet deck. "
                    "The deck is z = 0."
                ),
            )

            st.subheader("Box types")
            st.caption(
                "Add rows at the bottom; select rows to delete. "
                "Scroll sideways to edit all columns. "
                "Leave Color blank for automatic colors."
            )

            edited = st.data_editor(
                pd.DataFrame(DEFAULT_ROWS),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key="box_editor",
                column_config={
                    "Box Name / SKU": st.column_config.TextColumn(
                        required=True,
                        width="medium",
                    ),
                    "Length (x)": st.column_config.NumberColumn(
                        min_value=0.01,
                        step=0.1,
                        format="%.2f",
                        required=True,
                    ),
                    "Width (y)": st.column_config.NumberColumn(
                        min_value=0.01,
                        step=0.1,
                        format="%.2f",
                        required=True,
                    ),
                    "Height (z)": st.column_config.NumberColumn(
                        min_value=0.01,
                        step=0.1,
                        format="%.2f",
                        required=True,
                    ),
                    "Quantity": st.column_config.NumberColumn(
                        min_value=0,
                        step=1,
                        format="%d",
                        required=True,
                    ),
                    "Color": st.column_config.TextColumn(
                        help=(
                            "Hex color, such as #4C78A8. "
                            "Leave blank for automatic."
                        ),
                    ),
                    "Allow Rotation": st.column_config.CheckboxColumn(
                        default=True,
                        help="90° in X/Y only. Height stays upright.",
                    ),
                },
            )

            effort = st.selectbox(
                "Search effort",
                (
                    "Balanced",
                    "Fast",
                    "Thorough",
                ),
                help=(
                    "Try different carton orders, stacked columns, and "
                    "smaller footprints. Higher effort searches more layouts."
                ),
            )

            submitted = st.form_submit_button(
                "Pack pallet",
                type="primary",
                width="stretch",
            )

        st.caption(
            "Click Pack pallet to apply changes. "
            "The expansion slider runs entirely in the browser."
        )

    if (
        submitted
        or "packing_result" not in st.session_state
        or st.session_state.get("packing_revision") != PACKING_REVISION
    ):
        box_types, errors = parse_box_types(edited)

        if errors:
            for message in errors:
                st.error(message)

            if "packing_result" not in st.session_state:
                st.stop()

            st.warning(
                "Showing the previous valid result. "
                "Correct the input errors and pack again."
            )

        else:
            pallet = (
                float(pallet_length),
                float(pallet_width),
                float(max_height),
            )

            strategy_count = {
                "Balanced": 4,
                "Fast": 1,
                "Thorough": 8,
            }[effort]

            bar = st.progress(
                0.0, text="Searching supported placements…"
            )

            with st.spinner("Packing boxes…"):
                result = solve_packing(
                    pallet,
                    box_types,
                    strategy_count,
                    progress=lambda fraction, text: bar.progress(
                        fraction, text=text
                    ),
                )

            bar.empty()
            st.session_state["packing_result"] = result
            st.session_state["packing_revision"] = PACKING_REVISION

    result = st.session_state["packing_result"]

    requested = sum(box.quantity for box in result.box_types)
    packed = len(result.placements)
    packed_volume = sum(box.volume for box in result.placements)
    pallet_volume = math.prod(result.pallet)

    cols = st.columns(4)

    cols[0].metric(
        "Boxes packed / requested",
        f"{packed:,} / {requested:,}",
    )

    cols[1].metric(
        "Volume utilization",
        f"{100 * packed_volume / pallet_volume:.1f}%",
        help=(
            "Packed box volume divided by X × Y × max stack height. "
            "The wooden platform is excluded."
        ),
    )

    cols[2].metric(
        "Stack height",
        f"{result.stack_height:g} / {result.pallet[2]:g} in",
    )

    cols[3].metric(
        "Unplaced boxes",
        f"{sum(result.remaining):,}",
    )

    footprint_length, footprint_width = result.footprint
    footprint_cols = st.columns(3)

    footprint_cols[0].metric(
        "Occupied footprint",
        f"{footprint_length:g} × {footprint_width:g} in",
    )

    footprint_cols[1].metric(
        "Footprint area",
        f"{result.footprint_area:,.0f} in²",
    )

    occupied_volume = result.footprint_area * result.stack_height

    footprint_cols[2].metric(
        "Packed load density",
        f"{100 * packed_volume / occupied_volume:.1f}%" if occupied_volume else "0.0%",
        help="Carton volume divided by the occupied footprint × actual stack height.",
    )

    st.caption(
        f"Pallet: {result.pallet[0]:g} × "
        f"{result.pallet[1]:g} × {result.pallet[2]:g} in · "
        f"Best strategy: {result.strategy} · "
        f"{result.strategies_tried} layouts tried · "
        f"{result.elapsed:.2f} s"
    )

    center = result.center_of_gravity

    if center is not None:
        offset = math.hypot(
            center[0] - result.pallet[0] / 2,
            center[1] - result.pallet[1] / 2,
        )
        st.caption(
            f"Center of gravity (equal density): X = {center[0]:.2f}, "
            f"Y = {center[1]:.2f}, Z = {center[2]:.2f} in · "
            f"Horizontal offset from pallet center: {offset:.2f} in. "
            "This estimate uses volume as mass; carton weights and the "
            "wooden pallet are excluded."
        )

    show_envelope = st.checkbox(
        "Show packing boundary",
        value=True,
    )

    st.caption(
        "Use the slider below the model to move boxes apart. "
        "The center marker, metrics, and coordinates describe the "
        "compacted packing before expansion."
    )

    st.markdown(
        """
        <style>
            div[data-testid="stPlotlyChart"] {
                border: 1px solid black;
                box-sizing: border-box;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    figure = build_figure(result, show_envelope)
    figure = add_exploded_view_slider(figure, result)

    st.plotly_chart(
        figure,
        width="stretch",
        key="packing_chart",
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["orbitRotation"],
            "toImageButtonOptions": {
                "filename": "packed_pallet",
                "scale": 2,
            },
        },
    )

    st.caption(
        "Drag for turntable rotation · scroll to zoom · "
        "shift-drag to pan · click a SKU in the legend "
        "to hide/show its boxes."
    )

    summary_tab, coordinates_tab, method_tab = st.tabs([
        "Packing summary",
        "Placement coordinates",
        "How packing works",
    ])

    with summary_tab:
        counts = Counter(
            box.type_index for box in result.placements
        )

        summary = [
            {
                "SKU": box.sku,
                "Dimensions (in)": (
                    f"{box.length:g} × "
                    f"{box.width:g} × {box.height:g}"
                ),
                "Requested": box.quantity,
                "Packed": counts[index],
                "Unplaced": result.remaining[index],
                "Color": box.color,
                "Rotation allowed": box.allow_rotation,
            }
            for index, box in enumerate(result.box_types)
        ]

        if summary:
            st.dataframe(
                pd.DataFrame(summary),
                hide_index=True,
                width="stretch",
            )

        if sum(result.remaining):
            st.warning(
                f"{sum(result.remaining):,} box(es) remain unplaced "
                "in the best arrangement found."
            )

            unplaced = [
                {
                    "SKU": box.sku,
                    "Unplaced quantity": result.remaining[index],
                    "Reason": unplaced_reason(box, result.pallet),
                }
                for index, box in enumerate(result.box_types)
                if result.remaining[index]
            ]

            st.dataframe(
                pd.DataFrame(unplaced),
                hide_index=True,
                width="stretch",
            )

            st.download_button(
                "Download unplaced boxes (CSV)",
                records_csv(unplaced),
                file_name="unplaced_boxes.csv",
                mime="text/csv",
            )

        elif requested:
            st.success("All requested boxes are packed.")

        else:
            st.info(
                "Add a box type with a positive quantity "
                "and click Pack pallet."
            )

    with coordinates_tab:
        records = placement_records(result)

        st.caption(
            "Coordinates are lower-left-bottom corners after footprint "
            "optimization and centering. Sequence is a supported loading order."
        )

        if records:
            st.dataframe(
                pd.DataFrame(records),
                hide_index=True,
                width="stretch",
            )

            st.download_button(
                "Download placements (CSV)",
                records_csv(records),
                file_name="pallet_placements.csv",
                mime="text/csv",
            )

        else:
            st.info("No placements to display.")

    with method_tab:
        st.markdown(
            "The search tries different box orders and scans the pallet "
            "base and existing box-top planes from bottom to top. "
            "Candidate corners align with support edges, obstacle faces, "
            "and pallet walls. Every placement must remain inside the "
            "pallet, avoid existing boxes, and have its entire base "
            "supported. Adjacent boxes at the same height can jointly "
            "support a larger box. Failed types are retried after other "
            "types create new support.\n\n"
            "The selected arrangement maximizes **box count**, then "
            "**packed volume**, then minimizes **stack height** and "
            "**occupied footprint area**, in that order. This is a heuristic and does not "
            "prove global optimality or that remaining boxes cannot "
            "fit under another arrangement.\n\n"
            "The search compares bottom-up layers with stacked columns, "
            "then repacks within smaller rectangular boundaries without "
            "increasing the selected stack height. Boundaries include sums "
            "of carton edges, so cartons can meet without a fixed movement "
            "step. Search effort limits the number of boundaries and search "
            "time. Supporting cartons and the cartons above them are then "
            "moved as complete groups to close remaining gaps, preserving "
            "full support and checking the swept path for collisions. "
            "The complete load is centered on the pallet after compaction. "
            "The view and exported coordinates use this final layout; "
            "the center marker is recalculated assuming equal density "
            "(mass proportional to volume), excluding the pallet.\n\n"
            "Only upright X/Y rotations are allowed. Full geometric "
            "support is enforced; carton strength, weight limits, "
            "friction, and transport stability are not modeled.\n\n"
            "The expansion slider updates existing mesh and edge "
            "coordinates inside the browser. It does not rerun Python "
            "or recalculate the packing. Box dimensions stay fixed, "
            "and the pallet stays in place. Axis limits reserve room "
            "for the fully expanded view to keep the scale stable."
        )


if __name__ == "__main__":
    main()