#!/usr/bin/env python3
"""
Hierarchical CUDA IMA scanner.

This script intentionally leaves `ima_pattern_scanner_fast.py` untouched and
reuses its parsing/provenance logic, while changing only the final reporting
policy:

- T4 absorbs its member T2/T1 hits
- T2/T4 can absorb the immediate prefix T1 whose sink becomes the higher-tier
  source in the same local scope

The goal is to reduce layered double-counting such as:

    row_offsets[src] -> column_indices[offset]   (T1)
    column_indices[offset] -> depths[dst]        (T2)

where the first hit is a strict prefix of the second chain.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass

import ima_pattern_scanner_fast as base


@dataclass(frozen=True)
class ParsedSnippet:
    source: str
    sink: str
    via: str


def parse_snippet(snippet: str) -> ParsedSnippet:
    try:
        left, via = snippet.rsplit(" via ", 1)
        source, sink = left.split(" -> ", 1)
    except ValueError:
        return ParsedSnippet("", "", "")
    return ParsedSnippet(source.strip(), sink.strip(), via.strip())


def candidate_key(cand: base.CandidateAccess) -> tuple:
    return (
        cand.pattern,
        cand.line_start,
        cand.line_end,
        cand.snippet,
        cand.scope_key,
        cand.reuse_key,
        cand.anchor_line_start,
        cand.anchor_line_end,
        cand.sink_line_start,
        cand.sink_line_end,
        cand.sink_mode,
        cand.source_space,
        cand.sink_space,
    )


def hit_key(hit: base.PatternHit) -> tuple:
    return (
        hit.pattern,
        hit.line_start,
        hit.line_end,
        hit.snippet,
        hit.anchor_line_start,
        hit.anchor_line_end,
        hit.sink_line_start,
        hit.sink_line_end,
        hit.sink_mode,
    )


class HierarchicalFileAnalyzer(base.FileAnalyzer):
    def build_pattern_hits(self) -> list[base.PatternHit]:
        candidates = self.collect_candidates()
        parsed = {candidate_key(c): parse_snippet(c.snippet) for c in candidates}

        hits: list[base.PatternHit] = []
        suppressed: set[tuple] = set()

        grouped: dict[tuple[str, int, int], dict[str, list[base.CandidateAccess]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for cand in candidates:
            grouped[cand.scope_key][cand.reuse_key].append(cand)

        high_tier_sources: dict[tuple[str, int, int], set[str]] = defaultdict(set)

        for scope_key, scope_groups in grouped.items():
            for same_source_candidates in scope_groups.values():
                unique_sites = {
                    (
                        c.line_start,
                        c.line_end,
                        c.snippet,
                        c.anchor_line_start,
                        c.anchor_line_end,
                        c.sink_line_start,
                        c.sink_line_end,
                    )
                    for c in same_source_candidates
                }
                if len(unique_sites) < 2:
                    continue

                ordered = sorted(unique_sites, key=lambda item: (item[0], item[1], item[2]))
                line_start = min(item[0] for item in ordered)
                line_end = max(item[1] for item in ordered)
                snippet = " ; ".join(item[2] for item in ordered)
                hit = base.PatternHit(
                    pattern=4,
                    line_start=line_start,
                    line_end=line_end,
                    snippet=snippet,
                    anchor_line_start=min(item[3] for item in ordered),
                    anchor_line_end=max(item[4] for item in ordered),
                    sink_line_start=min(item[5] for item in ordered),
                    sink_line_end=max(item[6] for item in ordered),
                    sink_mode="read",
                    source_space=same_source_candidates[0].source_space,
                    sink_space=same_source_candidates[0].sink_space,
                )
                hits.append(hit)

                for cand in same_source_candidates:
                    key = candidate_key(cand)
                    if cand.pattern in {1, 2}:
                        suppressed.add(key)
                    parsed_snippet = parsed[key]
                    if parsed_snippet.source:
                        high_tier_sources[scope_key].add(parsed_snippet.source)

        for cand in candidates:
            key = candidate_key(cand)
            if key in suppressed:
                continue

            parsed_snippet = parsed[key]
            if cand.pattern == 2 and parsed_snippet.source:
                high_tier_sources[cand.scope_key].add(parsed_snippet.source)

        for cand in candidates:
            key = candidate_key(cand)
            if key in suppressed:
                continue

            parsed_snippet = parsed[key]
            if cand.pattern == 1 and parsed_snippet.sink in high_tier_sources[cand.scope_key]:
                continue

            hits.append(
                base.PatternHit(
                    pattern=cand.pattern,
                    line_start=cand.line_start,
                    line_end=cand.line_end,
                    snippet=cand.snippet,
                    anchor_line_start=cand.anchor_line_start,
                    anchor_line_end=cand.anchor_line_end,
                    sink_line_start=cand.sink_line_start,
                    sink_line_end=cand.sink_line_end,
                    sink_mode=cand.sink_mode,
                    source_space=cand.source_space,
                    sink_space=cand.sink_space,
                )
            )

        unique_hits = {hit_key(hit): hit for hit in hits}
        return sorted(
            unique_hits.values(),
            key=lambda h: (
                h.pattern,
                h.line_start,
                h.line_end,
                h.anchor_line_start or -1,
                h.sink_line_start or -1,
                h.snippet,
            ),
        )


def main() -> int:
    args = base.parse_args()
    input_dir = args.input_dir.resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    try:
        parser = base.build_parser()
    except base.ParserUnavailableError as exc:
        raise SystemExit(f"Parser setup failed: {exc}")

    files = list(base.iter_source_files(input_dir))
    if not files:
        raise SystemExit(
            f"No source files found under {input_dir} "
            f"with extensions: {', '.join(sorted(base.SOURCE_EXTENSIONS))}"
        )

    all_hits_by_file: dict[str, list[base.PatternHit]] = {}

    for path in files:
        analyzer = HierarchicalFileAnalyzer(
            path,
            parser,
            max_alias_depth=args.max_alias_depth,
            include_host=args.include_host,
        )
        hits = analyzer.build_pattern_hits()
        shown_name = base.display_file_name(input_dir, path)
        all_hits_by_file[shown_name] = hits
        base.print_file_report(shown_name, hits)

    base.print_overall_report(all_hits_by_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
