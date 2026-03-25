#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory


FILE_RE = re.compile(r"^([A-Za-z0-9_+\-]+\.cu)$")
COUNT_RE = re.compile(
    r"^Count\s+\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*$"
)

WORKLOAD_LABELS = {
    "bc": "BC",
    "bfs": "BFS",
    "cc": "CC",
    "mst": "MST",
    "pr": "PR",
    "scc": "SCC",
    "sgd": "SGD",
    "spmv": "SpMV",
    "sssp": "SSSP",
    "symgs": "SymGS",
    "tc": "TC",
    "vc": "VC",
}

PATTERN_ORDER = ("T1", "T2", "T3", "T4")
PATTERN_COLORS = {
    "T1": "#1f4e79",
    "T2": "#3e7cb1",
    "T3": "#d97b29",
    "T4": "#8fb8de",
}
EDGE_COLOR = "#415161"


@dataclass(frozen=True)
class FileSummary:
    file_name: str
    workload_key: str
    workload_label: str
    implementation_key: str
    implementation_label: str
    counts: dict[str, int]
    total: int

    def ratio(self, pattern: str) -> float:
        if self.total == 0:
            return 0.0
        return self.counts.get(pattern, 0) / self.total


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_log = script_dir / "statistics.log"
    default_output = script_dir / "figures" / "statistics_t1_t2_t3_t4_stacked.svg"

    parser = argparse.ArgumentParser(
        description="Plot T1/T2/T3/T4 stacked ratios from statistics.log."
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=default_log,
        help=f"Input log path (default: {default_log})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Output figure path (default: {default_output})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Raster DPI when saving PNG or other bitmap formats.",
    )
    parser.add_argument(
        "--include-zero-total",
        action="store_true",
        help="Keep entries whose total count is zero.",
    )
    return parser.parse_args()


def prettify_implementation(name: str) -> str:
    tokens = name.split("_")
    return " ".join(token.upper() if len(token) <= 3 else token for token in tokens)


def split_file_stem(file_name: str) -> tuple[str, str]:
    stem = Path(file_name).stem
    parts = stem.split("_", 1)
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[1]


def parse_log(path: Path, include_zero_total: bool) -> list[FileSummary]:
    rows: list[FileSummary] = []
    current_file: str | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        file_match = FILE_RE.match(raw_line.strip())
        if file_match:
            current_file = file_match.group(1)
            continue

        count_match = COUNT_RE.match(raw_line.rstrip())
        if count_match and current_file:
            counts = {
                "T1": int(count_match.group(1)),
                "T2": int(count_match.group(2)),
                "T3": int(count_match.group(3)),
                "T4": int(count_match.group(4)),
            }
            total = int(count_match.group(5))
            workload_key, implementation_key = split_file_stem(current_file)
            if total > 0 or include_zero_total:
                rows.append(
                    FileSummary(
                        file_name=current_file,
                        workload_key=workload_key,
                        workload_label=WORKLOAD_LABELS.get(workload_key, workload_key.upper()),
                        implementation_key=implementation_key,
                        implementation_label=prettify_implementation(implementation_key),
                        counts=counts,
                        total=total,
                    )
                )
            current_file = None

    if not rows:
        raise ValueError(f"No per-file statistics found in {path}")

    return rows


def grouped_rows(rows: Iterable[FileSummary]) -> OrderedDict[str, list[FileSummary]]:
    grouped: OrderedDict[str, list[FileSummary]] = OrderedDict()
    for row in rows:
        grouped.setdefault(row.workload_key, []).append(row)
    return grouped


def build_positions(groups: OrderedDict[str, list[FileSummary]]) -> tuple[list[float], list[tuple[str, float]]]:
    positions: list[float] = []
    group_centers: list[tuple[str, float]] = []
    cursor = 0.0
    intra_step = 1.0
    group_gap = 1.4

    for workload_key, items in groups.items():
        group_start = cursor
        for _ in items:
            positions.append(cursor)
            cursor += intra_step
        center = (group_start + (cursor - intra_step)) / 2.0
        group_centers.append((workload_key, center))
        cursor += group_gap

    return positions, group_centers


def plot(rows: list[FileSummary], output_path: Path, dpi: int) -> None:
    groups = grouped_rows(rows)
    flat_rows = [row for items in groups.values() for row in items]
    positions, group_centers = build_positions(groups)

    bar_count = len(flat_rows)
    fig_width = min(30.0, max(14.0, 0.48 * bar_count + 2.6))
    fig, ax = plt.subplots(figsize=(fig_width, 7.6))

    bottoms = [0.0] * len(flat_rows)
    for pattern in PATTERN_ORDER:
        heights = [row.ratio(pattern) for row in flat_rows]
        ax.bar(
            positions,
            heights,
            bottom=bottoms,
            width=0.82,
            color=PATTERN_COLORS[pattern],
            edgecolor=EDGE_COLOR,
            linewidth=0.8,
            label=pattern,
            zorder=3,
        )
        bottoms = [bottom + height for bottom, height in zip(bottoms, heights)]

    labels = [row.implementation_label for row in flat_rows]
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Ratio")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color="#d9dee5", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    boundary_cursor = 0
    for _, items in groups.items():
        boundary_cursor += len(items)
        if boundary_cursor < len(flat_rows):
            boundary_x = (positions[boundary_cursor - 1] + positions[boundary_cursor]) / 2.0
            ax.axvline(boundary_x, color="#c9ced6", linewidth=0.9, linestyle=":", zorder=1)

    for workload_key, center in group_centers:
        ax.text(
            center,
            -0.28,
            WORKLOAD_LABELS.get(workload_key, workload_key.upper()),
            transform=trans,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#1f2933",
        )

    ax.text(
        positions[0] - 1.15,
        -0.28,
        "Workload",
        transform=trans,
        ha="right",
        va="top",
        fontsize=10,
        color="#52606d",
    )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.spines["left"].set_color("#7b8794")
    ax.spines["bottom"].set_color("#7b8794")
    ax.tick_params(axis="x", colors="#243b53")
    ax.tick_params(axis="y", colors="#243b53")

    fig.subplots_adjust(left=0.07, right=0.995, top=0.82, bottom=0.34)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    rows = parse_log(args.log.resolve(), include_zero_total=args.include_zero_total)
    plot(rows, args.output.resolve(), args.dpi)
    print(f"Wrote figure: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
