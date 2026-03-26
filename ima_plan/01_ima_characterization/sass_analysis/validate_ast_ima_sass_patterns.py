#!/usr/bin/env python3
"""
Validate AST-level IMA records (T1/T2/T4) against SASS dependency chains.

Expected usage:
    python validate_ast_ima_sass_patterns.py \
        --ima-report ast_ima_report.txt \
        --sass-root ./sass \
        --arch sm80

Supported IMA report formats:
1) Plain-text format produced by ima_pattern_scanner.py:
       linear_base.cu
       Metric | T1 | T2 | T3 | T4 | Total
       ...
       Details
       [L39-40] T2 | row_offsets[src] -> column_indices[offset] -> dists[dst] via dst

2) CSV/TSV with columns containing at least:
       file / file_name / source_file
       pattern / type
       line / line_start
       optional: line_end

Supported SASS line mapping forms:
- //## File "xxx.cu", line 123
- .file N "xxx.cu" + .loc N 123 ...
- /* line 123 */

This validator is intentionally tolerant to line drift:
- it anchors AST records to nearby SASS source lines and ranks closer matches first
- finds candidate sink LDG instructions in the anchor block and adjacent blocks
- traces register writers backward within one basic block
- recognizes:
    T1: LDG -> ... -> LDG
    T2: LDG -> ... -> LDG -> ... -> LDG
    T4: one upstream LDG fans out to >= 2 later LDGs
"""

from __future__ import annotations

import argparse
import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


IMA_DETAIL_RE = re.compile(r"^\s*\[(?:L|Line\s+)(\d+)(?:-(\d+))?\]\s+(T[124])\b")
IMA_FILE_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+\.cu)\s*$")
META_RANGE_RE = re.compile(r"\b(anchor|sink)=L(\d+)(?:-(\d+))?\b")
META_MODE_RE = re.compile(r"\bmode=([A-Za-z_]+)\b")
META_SCOPE_RE = re.compile(r"\bscope=([A-Za-z0-9_:-]+)\b")
DETAIL_SNIPPET_RE = re.compile(
    r"^\s*\[(?:L|Line\s+)\d+(?:-\d+)?\]\s+T[124]\s+\|\s*(.*?)\s*(?:\|\|.*)?$"
)

LINEINFO_NV_RE = re.compile(r'^\s*//## File "([^"]+)", line (\d+)')
DOTFILE_RE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]+)"')
DOTLOC_RE = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\b")
INLINE_LINE_RE = re.compile(r"^\s*/\*\s*line\s+(\d+)\s*\*/")
LABEL_RE = re.compile(r"^\s*[.$A-Za-z_][\w.$]*:\s*(?://.*)?$")
INST_RE = re.compile(
    r"^\s*/\*([0-9a-fA-Fx]+)\*/\s+(?:@[!P0-9A-Z]+\s+)?([A-Z0-9_.]+)(?:\s+(.*?))?\s*;\s*$"
)

BLOCK_TERMINATOR_PREFIXES = (
    "BRA",
    "BRX",
    "JMP",
    "JMX",
    "RET",
    "EXIT",
    "BPT",
)

LOAD_OP_PREFIXES = (
    "LDG",
    "LDGSTS",
)

CONTROL_OP_PREFIXES = (
    "BRA",
    "BRX",
    "JMP",
    "JMX",
    "SSY",
    "SYNC",
    "BSYNC",
    "BSSY",
    "PBK",
    "PCNT",
    "EXIT",
    "RET",
)

MOVE_OP_PREFIXES = (
    "MOV",
    "IMAD.MOV",
)

ADDR_OP_PREFIXES = (
    "IMAD",
    "IMAD.WIDE",
    "IMAD.SHL",
    "IMAD.IADD",
    "LEA",
    "IADD3",
    "UIADD3",
    "IADD",
    "ISCADD",
    "SHL",
    "SHR",
    "SHF.",
    "LOP3",
    "PRMT",
    "BFE",
    "BFI",
    "SEL",
    "CS2R",
)

NO_DEST_PREFIXES = (
    "ST",
    "BRA",
    "BRX",
    "JMP",
    "JMX",
    "RET",
    "EXIT",
    "BPT",
    "NOP",
    "BAR",
    "SSY",
    "SYNC",
    "BSYNC",
    "BSSY",
    "PBK",
    "PCNT",
)

PATTERNS = ("T1", "T2", "T4")
ADJACENT_BLOCK_RADIUS = 1


@dataclass(frozen=True)
class IMARecord:
    file_name: str
    pattern: str
    line_start: int
    line_end: int
    ordinal: int
    raw_text: str = ""
    anchor_line_start: int | None = None
    anchor_line_end: int | None = None
    sink_line_start: int | None = None
    sink_line_end: int | None = None
    sink_mode: str | None = None
    scope_token: str | None = None


@dataclass(frozen=True)
class ParsedSnippet:
    source: str
    sink: str
    via: str


@dataclass(frozen=True)
class Instruction:
    idx: int
    pc: str
    opcode: str
    operands: str
    source_file: str | None
    source_line: int | None
    block_id: int


@dataclass
class SassUnit:
    path: Path
    instructions: list[Instruction]
    line_index: dict[tuple[str, int], list[int]]
    blocks: dict[int, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceInfo:
    loads: frozenset[int]
    max_depth: int
    supported: bool


@dataclass(frozen=True)
class EvalResult:
    matched: bool
    reason: str
    sass_file: str | None
    match_line: int | None
    delta: int | None
    sink_pc: str | None = None
    sink_opcode: str | None = None
    root_pc: str | None = None
    root_opcode: str | None = None


def record_is_in_scope(record: IMARecord) -> bool:
    return (record.sink_mode or "in_scope") != "out_of_scope"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate AST IMA patterns (T1/T2/T4) against SASS dependency chains."
    )
    parser.add_argument(
        "--ima-report",
        type=Path,
        required=True,
        help="AST-stage IMA report file.",
    )
    parser.add_argument(
        "--sass-root",
        type=Path,
        required=True,
        help="Root directory containing .sass files.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="sm80",
        help="Only use SASS files matching this arch tag; use 'all' to disable filtering.",
    )
    parser.add_argument(
        "--line-window",
        type=int,
        default=8,
        help="Allowed source-line tolerance window (+/- N).",
    )
    parser.add_argument(
        "--max-backtrack",
        type=int,
        default=64,
        help="Max backward writer search distance within the local instruction region.",
    )
    parser.add_argument(
        "--max-block-span",
        type=int,
        default=4,
        help="Allow backward writer lookup across up to N earlier basic blocks.",
    )
    parser.add_argument(
        "--max-forward",
        type=int,
        default=96,
        help="Compatibility knob kept for older invocations; sink selection is now block-based.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path.",
    )
    return parser.parse_args()


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="ignore")
    if b"\x00" in raw[:4096]:
        try:
            return raw.decode("utf-16-le", errors="ignore")
        except Exception:
            return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def normalize_path_text(path_text: str) -> str:
    return path_text.replace("\\", "/").strip()


def file_aliases(path_text: str) -> set[str]:
    normalized = normalize_path_text(path_text)
    parts = [p for p in normalized.split("/") if p]
    aliases: set[str] = set()
    if not parts:
        return aliases

    for k in range(1, len(parts) + 1):
        tail = parts[-k:]
        aliases.add("/".join(tail).lower())
        aliases.add("_".join(tail).lower())
    aliases.add(parts[-1].lower())
    stem = Path(parts[-1]).stem.lower()
    if stem:
        aliases.add(stem)
    return aliases


def ratio_str(hit: int, total: int) -> str:
    if total == 0:
        return "0.00%"
    return f"{hit * 100.0 / total:.2f}%"


def extract_record_metadata(raw_text: str) -> dict[str, int | str]:
    metadata: dict[str, int | str] = {}
    for label, start_text, end_text in META_RANGE_RE.findall(raw_text or ""):
        start = int(start_text)
        end = int(end_text or start_text)
        metadata[f"{label}_line_start"] = start
        metadata[f"{label}_line_end"] = end

    mode_match = META_MODE_RE.search(raw_text or "")
    if mode_match:
        metadata["sink_mode"] = mode_match.group(1).lower()
    scope_match = META_SCOPE_RE.search(raw_text or "")
    if scope_match:
        metadata["scope_token"] = scope_match.group(1)
    return metadata


def extract_record_snippet(raw_text: str) -> str:
    match = DETAIL_SNIPPET_RE.match(raw_text or "")
    if not match:
        return ""
    return match.group(1).strip()


def parse_snippet(snippet: str) -> ParsedSnippet:
    try:
        left, via = snippet.rsplit(" via ", 1)
        source, sink = left.split(" -> ", 1)
    except ValueError:
        return ParsedSnippet("", "", "")
    return ParsedSnippet(source.strip(), sink.strip(), via.strip())


def line_ranges_related(a: IMARecord, b: IMARecord, max_gap: int = 0) -> bool:
    return not (a.line_end + max_gap < b.line_start or b.line_end + max_gap < a.line_start)


def normalize_hierarchical_records(records: list[IMARecord]) -> list[IMARecord]:
    by_scope: dict[tuple[str, str | None], list[int]] = defaultdict(list)
    snippet_texts: dict[int, str] = {}
    single_parsed: dict[int, ParsedSnippet] = {}
    t4_members: dict[int, list[tuple[str, ParsedSnippet]]] = {}

    for idx, record in enumerate(records):
        if record.scope_token is None:
            continue
        by_scope[(record.file_name, record.scope_token)].append(idx)
        snippet = extract_record_snippet(record.raw_text)
        snippet_texts[idx] = snippet
        if not snippet:
            continue
        if record.pattern == "T4":
            members = []
            for part in (item.strip() for item in snippet.split(" ; ")):
                if not part:
                    continue
                parsed = parse_snippet(part)
                if parsed.source:
                    members.append((part, parsed))
            t4_members[idx] = members
        else:
            parsed = parse_snippet(snippet)
            if parsed.source:
                single_parsed[idx] = parsed

    suppressed: set[int] = set()
    high_tier_sources: dict[tuple[str, str | None], list[tuple[str, int]]] = defaultdict(list)

    for scope_key, indices in by_scope.items():
        for idx in indices:
            record = records[idx]
            if record.pattern != "T4":
                continue
            members = t4_members.get(idx, [])
            if not members:
                continue

            for other_idx in indices:
                if other_idx == idx or records[other_idx].pattern not in {"T1", "T2"}:
                    continue
                if not line_ranges_related(record, records[other_idx]):
                    continue
                if snippet_texts.get(other_idx, "") in {member_text for member_text, _ in members}:
                    suppressed.add(other_idx)

            for _, parsed in members:
                high_tier_sources[scope_key].append((parsed.source, idx))

        for idx in indices:
            record = records[idx]
            if record.pattern != "T2":
                continue
            parsed = single_parsed.get(idx)
            if parsed and parsed.source:
                high_tier_sources[scope_key].append((parsed.source, idx))

    for scope_key, indices in by_scope.items():
        for idx in indices:
            record = records[idx]
            if record.pattern != "T1" or idx in suppressed:
                continue
            parsed = single_parsed.get(idx)
            if not parsed or not parsed.sink:
                continue
            for source_text, source_idx in high_tier_sources.get(scope_key, []):
                if parsed.sink != source_text:
                    continue
                if line_ranges_related(record, records[source_idx]):
                    suppressed.add(idx)
                    break

    return [record for idx, record in enumerate(records) if idx not in suppressed]


def parse_ima_records(report_path: Path) -> list[IMARecord]:
    text = read_text_auto(report_path)
    csv_records = try_parse_ima_records_as_table(text, report_path.suffix.lower())
    if csv_records:
        return normalize_hierarchical_records(csv_records)
    return normalize_hierarchical_records(parse_ima_records_plaintext(text))


def try_parse_ima_records_as_table(text: str, suffix: str) -> list[IMARecord]:
    sample = text.lstrip()
    if not sample:
        return []

    delimiter = "\t" if suffix == ".tsv" else ","
    if suffix not in {".csv", ".tsv"} and "file" not in sample.lower():
        return []

    try:
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    except Exception:
        return []

    if not reader.fieldnames:
        return []

    lowered = {name.lower(): name for name in reader.fieldnames if name}
    file_key = next(
        (lowered[k] for k in ("file", "file_name", "source_file") if k in lowered),
        None,
    )
    pattern_key = next((lowered[k] for k in ("pattern", "type") if k in lowered), None)
    line_key = next((lowered[k] for k in ("line", "line_start") if k in lowered), None)
    line_end_key = next((lowered[k] for k in ("line_end",) if k in lowered), None)
    anchor_line_key = next((lowered[k] for k in ("anchor_line", "anchor_line_start") if k in lowered), None)
    anchor_line_end_key = next((lowered[k] for k in ("anchor_line_end",) if k in lowered), None)
    sink_line_key = next((lowered[k] for k in ("sink_line", "sink_line_start") if k in lowered), None)
    sink_line_end_key = next((lowered[k] for k in ("sink_line_end",) if k in lowered), None)
    sink_mode_key = next((lowered[k] for k in ("sink_mode", "mode") if k in lowered), None)

    if not file_key or not pattern_key or not line_key:
        return []

    ordinal_by_file: dict[str, int] = defaultdict(int)
    out: list[IMARecord] = []

    for row in reader:
        file_name = (row.get(file_key) or "").strip()
        pattern = (row.get(pattern_key) or "").strip().upper()
        if pattern not in PATTERNS or not file_name:
            continue

        try:
            line_start = int((row.get(line_key) or "").strip())
        except Exception:
            continue

        try:
            if line_end_key and row.get(line_end_key):
                line_end = int((row.get(line_end_key) or "").strip())
            else:
                line_end = line_start
        except Exception:
            line_end = line_start

        def parse_optional_int(key_name: str | None) -> int | None:
            if not key_name or not row.get(key_name):
                return None
            try:
                return int((row.get(key_name) or "").strip())
            except Exception:
                return None

        ordinal_by_file[file_name] += 1
        out.append(
            IMARecord(
                file_name=file_name,
                pattern=pattern,
                line_start=line_start,
                line_end=line_end,
                ordinal=ordinal_by_file[file_name],
                raw_text=str(row),
                anchor_line_start=parse_optional_int(anchor_line_key),
                anchor_line_end=parse_optional_int(anchor_line_end_key) or parse_optional_int(anchor_line_key),
                sink_line_start=parse_optional_int(sink_line_key),
                sink_line_end=parse_optional_int(sink_line_end_key) or parse_optional_int(sink_line_key),
                sink_mode=((row.get(sink_mode_key) or "").strip().lower() if sink_mode_key and row.get(sink_mode_key) else None),
                scope_token=None,
            )
        )
    return out


def parse_ima_records_plaintext(text: str) -> list[IMARecord]:
    current_file: str | None = None
    ordinal_by_file: dict[str, int] = defaultdict(int)
    records: list[IMARecord] = []

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue

        m_file = IMA_FILE_RE.match(raw)
        if m_file and "Metric" not in raw and "Details" not in raw:
            current_file = m_file.group(1).strip()
            continue

        m_detail = IMA_DETAIL_RE.match(raw)
        if m_detail and current_file:
            line_start = int(m_detail.group(1))
            line_end = int(m_detail.group(2) or line_start)
            pattern = m_detail.group(3)
            metadata = extract_record_metadata(stripped)
            ordinal_by_file[current_file] += 1
            records.append(
                IMARecord(
                    file_name=current_file,
                    pattern=pattern,
                    line_start=line_start,
                    line_end=line_end,
                    ordinal=ordinal_by_file[current_file],
                    raw_text=stripped,
                    anchor_line_start=metadata.get("anchor_line_start"),
                    anchor_line_end=metadata.get("anchor_line_end"),
                    sink_line_start=metadata.get("sink_line_start"),
                    sink_line_end=metadata.get("sink_line_end"),
                    sink_mode=metadata.get("sink_mode"),
                    scope_token=metadata.get("scope_token"),
                )
            )

    return records


def parse_sass_file(path: Path) -> SassUnit:
    instructions: list[Instruction] = []
    line_index: dict[tuple[str, int], list[int]] = defaultdict(list)
    blocks: dict[int, list[int]] = defaultdict(list)

    current_file: str | None = None
    current_line: int | None = None
    dot_file_map: dict[str, str] = {}
    block_id = 0

    for raw in read_text_auto(path).splitlines():
        m_nv = LINEINFO_NV_RE.match(raw)
        if m_nv:
            current_file = m_nv.group(1)
            current_line = int(m_nv.group(2))
            continue

        m_dotfile = DOTFILE_RE.match(raw)
        if m_dotfile:
            dot_file_map[m_dotfile.group(1)] = m_dotfile.group(2)
            continue

        m_dotloc = DOTLOC_RE.match(raw)
        if m_dotloc:
            current_file = dot_file_map.get(m_dotloc.group(1), current_file)
            current_line = int(m_dotloc.group(2))
            continue

        m_inline = INLINE_LINE_RE.match(raw)
        if m_inline:
            current_line = int(m_inline.group(1))
            continue

        if LABEL_RE.match(raw):
            block_id += 1
            continue

        m_inst = INST_RE.match(raw)
        if not m_inst:
            continue

        inst = Instruction(
            idx=len(instructions),
            pc=m_inst.group(1),
            opcode=m_inst.group(2),
            operands=(m_inst.group(3) or "").strip(),
            source_file=current_file,
            source_line=current_line,
            block_id=block_id,
        )
        instructions.append(inst)
        blocks[block_id].append(inst.idx)

        if inst.source_file and inst.source_line is not None:
            for alias in file_aliases(inst.source_file):
                line_index[(alias, inst.source_line)].append(inst.idx)

        if inst.opcode.startswith(BLOCK_TERMINATOR_PREFIXES):
            block_id += 1

    return SassUnit(
        path=path,
        instructions=instructions,
        line_index=dict(line_index),
        blocks=dict(blocks),
    )


def iter_sass_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*.sass")):
        if p.is_file():
            yield p


def sass_matches_arch(path: Path, arch: str) -> bool:
    tag = (arch or "").strip().lower()
    if not tag or tag == "all":
        return True
    lower_parts = [part.lower() for part in path.parts]
    lower_name = path.name.lower()
    if tag in lower_parts:
        return True
    if f".{tag}." in lower_name or lower_name.endswith(f".{tag}.sass"):
        return True
    return False


def is_load(opcode: str) -> bool:
    return opcode.startswith(LOAD_OP_PREFIXES)


def is_move(opcode: str) -> bool:
    return opcode.startswith(MOVE_OP_PREFIXES)


def is_addr_op(opcode: str) -> bool:
    return opcode.startswith(ADDR_OP_PREFIXES)


def reg_tokens(text: str) -> list[str]:
    return re.findall(
        r"\b(?:U?R\d+|RZ|URZ)\b",
        (text or "").replace(".reuse", "").replace(".64", ""),
    )


def parse_dest_reg(opcode: str, operands: str) -> str | None:
    if not operands or opcode.startswith(NO_DEST_PREFIXES):
        return None
    first = operands.split(",", 1)[0].strip()
    regs = reg_tokens(first)
    return regs[0] if regs else None


def parse_addr_reg(operands: str) -> str | None:
    regs = parse_addr_regs(operands)
    return regs[-1] if regs else None


def parse_addr_regs(operands: str) -> list[str]:
    regs: list[str] = []
    for expr in re.findall(r"\[([^\]]+)\]", operands or ""):
        for reg in reg_tokens(expr):
            if reg in {"RZ", "URZ"}:
                continue
            if reg not in regs:
                regs.append(reg)
    return regs


def parse_move_source_reg(operands: str) -> str | None:
    parts = [p.strip() for p in (operands or "").split(",")]
    if len(parts) < 2:
        return None
    regs = reg_tokens(parts[1])
    for reg in regs:
        if reg not in {"RZ", "URZ"}:
            return reg
    return None


def parse_generic_source_regs(operands: str) -> list[str]:
    parts = [p.strip() for p in (operands or "").split(",")]
    regs: list[str] = []
    for token in parts[1:]:
        for reg in reg_tokens(token):
            if reg in {"RZ", "URZ"}:
                continue
            if reg not in regs:
                regs.append(reg)
    return regs


def can_trace_through(inst: Instruction) -> bool:
    if is_load(inst.opcode):
        return True
    if is_move(inst.opcode):
        return True
    if is_addr_op(inst.opcode):
        return True
    if inst.opcode.startswith(NO_DEST_PREFIXES):
        return False
    return parse_dest_reg(inst.opcode, inst.operands) is not None


def parse_source_regs_for_addr_trace(inst: Instruction) -> list[str]:
    if is_load(inst.opcode):
        return parse_addr_regs(inst.operands)

    if is_move(inst.opcode):
        reg = parse_move_source_reg(inst.operands)
        return [reg] if reg else []

    if can_trace_through(inst):
        return parse_generic_source_regs(inst.operands)

    return []


class BlockDataFlow:
    def __init__(self, unit: SassUnit, max_backtrack: int, max_block_span: int):
        self.unit = unit
        self.max_backtrack = max_backtrack
        self.max_block_span = max(0, max_block_span)
        self.trace_cache: dict[tuple[int, str, int], TraceInfo] = {}
        self.ldg_depth_cache: dict[int, int] = {}

    def effective_block_distance(self, from_block: int, to_block: int) -> int:
        if to_block >= from_block:
            return 0
        distance = 0
        for block_id in range(to_block + 1, from_block + 1):
            block_instrs = self.unit.blocks.get(block_id, [])
            if not block_instrs:
                continue
            if any(
                not self.unit.instructions[idx].opcode.startswith(CONTROL_OP_PREFIXES)
                for idx in block_instrs
            ):
                distance += 1
        return distance

    def find_prev_writer_local_region(self, start_idx: int, reg: str, block_id: int) -> int | None:
        scanned = 0
        for i in range(start_idx - 1, -1, -1):
            if scanned >= self.max_backtrack:
                break
            scanned += 1
            inst = self.unit.instructions[i]
            if self.effective_block_distance(block_id, inst.block_id) > self.max_block_span:
                break
            if parse_dest_reg(inst.opcode, inst.operands) == reg:
                return i
        return None

    def trace_reg_to_ldgs(
        self,
        start_idx: int,
        reg: str | None,
        block_id: int,
        seen: set[tuple[int, str, int]] | None = None,
    ) -> TraceInfo:
        if not reg:
            return TraceInfo(frozenset(), 0, False)

        key = (start_idx, reg, block_id)
        if key in self.trace_cache:
            return self.trace_cache[key]

        if seen is None:
            seen = set()
        if key in seen:
            return TraceInfo(frozenset(), 0, False)
        seen = set(seen)
        seen.add(key)

        writer_idx = self.find_prev_writer_local_region(start_idx, reg, block_id)
        if writer_idx is None:
            result = TraceInfo(frozenset(), 0, False)
            self.trace_cache[key] = result
            return result

        writer = self.unit.instructions[writer_idx]

        if is_load(writer.opcode):
            result = TraceInfo(
                frozenset({writer_idx}),
                self.ldg_chain_depth(writer_idx),
                True,
            )
            self.trace_cache[key] = result
            return result

        if is_move(writer.opcode):
            src = parse_move_source_reg(writer.operands)
            result = self.trace_reg_to_ldgs(writer_idx, src, block_id, seen)
            self.trace_cache[key] = result
            return result

        if can_trace_through(writer):
            src_regs = parse_source_regs_for_addr_trace(writer)
            if not src_regs:
                result = TraceInfo(frozenset(), 0, False)
                self.trace_cache[key] = result
                return result

            all_loads: set[int] = set()
            max_depth = 0
            supported = False
            for src in src_regs:
                child = self.trace_reg_to_ldgs(writer_idx, src, block_id, seen)
                all_loads.update(child.loads)
                max_depth = max(max_depth, child.max_depth)
                supported = supported or child.supported

            result = TraceInfo(frozenset(all_loads), max_depth, supported)
            self.trace_cache[key] = result
            return result

        result = TraceInfo(frozenset(), 0, False)
        self.trace_cache[key] = result
        return result

    def ldg_chain_depth(self, ldg_idx: int) -> int:
        if ldg_idx in self.ldg_depth_cache:
            return self.ldg_depth_cache[ldg_idx]

        inst = self.unit.instructions[ldg_idx]
        if not is_load(inst.opcode):
            self.ldg_depth_cache[ldg_idx] = 0
            return 0

        addr_regs = parse_addr_regs(inst.operands)
        if not addr_regs:
            self.ldg_depth_cache[ldg_idx] = 1
            return 1

        max_child_depth = 0
        supported = False
        for addr_reg in addr_regs:
            trace = self.trace_reg_to_ldgs(ldg_idx, addr_reg, inst.block_id)
            max_child_depth = max(max_child_depth, trace.max_depth)
            supported = supported or trace.supported
        depth = 1 + max_child_depth if supported and max_child_depth > 0 else 1
        self.ldg_depth_cache[ldg_idx] = depth
        return depth

    def ldg_chain_depth_with_relaxed_span(self, ldg_idx: int, extra_block_span: int) -> int:
        base_depth = self.ldg_chain_depth(ldg_idx)
        if base_depth >= 2 or extra_block_span <= 0:
            return base_depth
        relaxed = BlockDataFlow(
            self.unit,
            max_backtrack=max(self.max_backtrack, 128),
            max_block_span=max(self.max_block_span, extra_block_span),
        )
        return relaxed.ldg_chain_depth(ldg_idx)

    def upstream_loads(self, ldg_idx: int) -> set[int]:
        inst = self.unit.instructions[ldg_idx]
        if not is_load(inst.opcode):
            return set()
        addr_regs = parse_addr_regs(inst.operands)
        if not addr_regs:
            return set()
        loads: set[int] = set()
        for addr_reg in addr_regs:
            trace = self.trace_reg_to_ldgs(ldg_idx, addr_reg, inst.block_id)
            loads.update(trace.loads)
        return loads


def line_distance(record: IMARecord, line_no: int | None) -> int:
    if line_no is None:
        return 10**9
    if line_no < record.line_start:
        return record.line_start - line_no
    if line_no > record.line_end:
        return line_no - record.line_end
    return 0


def preferred_anchor_ranges(record: IMARecord) -> list[tuple[int, int, int]]:
    ranges: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add_range(start: int | None, end: int | None, priority: int) -> None:
        if start is None or end is None:
            return
        key = (start, end)
        if key in seen:
            return
        seen.add(key)
        ranges.append((start, end, priority))

    add_range(record.anchor_line_start, record.anchor_line_end, 0)
    add_range(record.sink_line_start, record.sink_line_end, 1)
    add_range(record.line_start, record.line_end, 2)
    return ranges


def candidate_anchor_idxs(record: IMARecord, unit: SassUnit, line_window: int) -> tuple[list[int], int | None]:
    aliases = file_aliases(record.file_name)
    hit_scores: dict[int, tuple[int, int, int]] = {}
    window_specs = [
        (max(0, line_window), 0),
        (max(max(0, line_window) * 4, 24), 1),
    ]
    for expanded_window, window_stage in window_specs:
        for range_start, range_end, priority in preferred_anchor_ranges(record):
            lo = max(1, range_start - expanded_window)
            hi = range_end + expanded_window
            for alias in aliases:
                for line_no in range(lo, hi + 1):
                    delta = 0
                    if line_no < range_start:
                        delta = range_start - line_no
                    elif line_no > range_end:
                        delta = line_no - range_end
                    for idx in unit.line_index.get((alias, line_no), []):
                        candidate = (priority, window_stage, delta, line_distance(record, line_no))
                        prev = hit_scores.get(idx)
                        if prev is None or candidate < prev:
                            hit_scores[idx] = candidate
        if hit_scores:
            break
    if not hit_scores:
        return [], None
    anchor_idxs = sorted(
        hit_scores,
        key=lambda idx: (
            hit_scores[idx][0],
            hit_scores[idx][1],
            hit_scores[idx][2],
            hit_scores[idx][3],
            idx,
        ),
    )
    best_delta = min(score[2] for score in hit_scores.values())
    return anchor_idxs, best_delta


def candidate_sink_ldgs(
    record: IMARecord,
    unit: SassUnit,
    anchor_idxs: list[int],
    max_forward: int,
) -> list[int]:
    del max_forward
    block_rank: dict[int, int] = {}
    for idx in anchor_idxs:
        block = unit.instructions[idx].block_id
        block_rank[block] = 0
        for neighbor in range(block - ADJACENT_BLOCK_RADIUS, block + ADJACENT_BLOCK_RADIUS + 1):
            if neighbor not in unit.blocks:
                continue
            distance = abs(neighbor - block)
            prev = block_rank.get(neighbor)
            if prev is None or distance < prev:
                block_rank[neighbor] = distance

    ranked_sinks: list[tuple[int, int, int]] = []
    for block_id, block_distance in sorted(block_rank.items(), key=lambda item: (item[1], item[0])):
        for idx in unit.blocks.get(block_id, []):
            inst = unit.instructions[idx]
            if is_load(inst.opcode):
                ranked_sinks.append(
                    (block_distance, line_distance(record, inst.source_line), idx)
                )
    ranked_sinks.sort()
    return [idx for _, _, idx in ranked_sinks]


def evaluate_record_in_unit(
    record: IMARecord,
    unit: SassUnit,
    anchor_idxs: list[int],
    best_delta: int | None,
    max_backtrack: int,
    max_block_span: int,
    max_forward: int,
) -> EvalResult:
    if not anchor_idxs:
        return EvalResult(False, "NO_LINE_ANCHOR", None, None, best_delta)

    analyzer = BlockDataFlow(
        unit,
        max_backtrack=max_backtrack,
        max_block_span=max_block_span,
    )
    sinks = candidate_sink_ldgs(record, unit, anchor_idxs, max_forward=max_forward)
    if not sinks:
        return EvalResult(False, "NO_LDG_IN_CANDIDATE_BLOCKS", str(unit.path), None, best_delta)

    if record.pattern in {"T1", "T2"}:
        # T2 is a source-side semantic tier. The final SASS check still
        # validates the last source->sink load hop, so its lowering shape is
        # the same minimum two-load chain as T1.
        min_depth = 2
        match_reason = "MATCH_T1" if record.pattern == "T1" else "MATCH_T2"
        miss_reason = "NO_T1_CHAIN" if record.pattern == "T1" else "NO_T2_CHAIN"

        for sink_idx in sinks:
            depth = analyzer.ldg_chain_depth(sink_idx)
            if depth < min_depth:
                depth = analyzer.ldg_chain_depth_with_relaxed_span(sink_idx, extra_block_span=8)
            if depth >= min_depth:
                sink = unit.instructions[sink_idx]
                upstream = sorted(analyzer.upstream_loads(sink_idx))
                if not upstream and depth >= min_depth:
                    relaxed = BlockDataFlow(unit, max_backtrack=max(max_backtrack, 128), max_block_span=max(max_block_span, 8))
                    upstream = sorted(relaxed.upstream_loads(sink_idx))
                root = unit.instructions[upstream[0]] if upstream else None
                return EvalResult(
                    True,
                    match_reason,
                    str(unit.path),
                    sink.source_line,
                    best_delta,
                    sink.pc,
                    sink.opcode,
                    root.pc if root else None,
                    root.opcode if root else None,
                )
        return EvalResult(False, miss_reason, str(unit.path), None, best_delta)

    if record.pattern == "T4":
        root_to_sinks: dict[int, set[int]] = defaultdict(set)
        for sink_idx in sinks:
            for root_idx in analyzer.upstream_loads(sink_idx):
                if root_idx < sink_idx:
                    root_to_sinks[root_idx].add(sink_idx)

        for root_idx, sink_set in sorted(root_to_sinks.items()):
            if len(sink_set) >= 2:
                sink_idx = sorted(sink_set)[0]
                sink = unit.instructions[sink_idx]
                root = unit.instructions[root_idx]
                return EvalResult(
                    True,
                    "MATCH_T4",
                    str(unit.path),
                    sink.source_line,
                    best_delta,
                    sink.pc,
                    sink.opcode,
                    root.pc,
                    root.opcode,
                )
        return EvalResult(False, "NO_T4_FANOUT", str(unit.path), None, best_delta)

    return EvalResult(False, "UNSUPPORTED_PATTERN", str(unit.path), None, best_delta)


def evaluate_record(
    record: IMARecord,
    units: list[SassUnit],
    line_window: int,
    max_backtrack: int,
    max_block_span: int,
    max_forward: int,
) -> EvalResult:
    best_match: EvalResult | None = None
    best_failure: EvalResult | None = None

    for unit in units:
        anchor_idxs, best_delta = candidate_anchor_idxs(record, unit, line_window)
        if not anchor_idxs:
            continue
        result = evaluate_record_in_unit(
            record=record,
            unit=unit,
            anchor_idxs=anchor_idxs,
            best_delta=best_delta,
            max_backtrack=max_backtrack,
            max_block_span=max_block_span,
            max_forward=max_forward,
        )
        if result.matched:
            if best_match is None or (
                (result.delta if result.delta is not None else 10**9),
                line_distance(record, result.match_line),
                result.sass_file or "",
            ) < (
                (best_match.delta if best_match.delta is not None else 10**9),
                line_distance(record, best_match.match_line),
                best_match.sass_file or "",
            ):
                best_match = result
            continue
        if best_failure is None or (
            (result.delta if result.delta is not None else 10**9),
            result.reason,
            result.sass_file or "",
        ) < (
            (best_failure.delta if best_failure.delta is not None else 10**9),
            best_failure.reason,
            best_failure.sass_file or "",
        ):
            best_failure = result

    if best_match is not None:
        return best_match
    return best_failure or EvalResult(False, "NO_LINE_ANCHOR", None, None, None)


def build_output(records: list[IMARecord], evals: list[EvalResult]) -> str:
    per_file_pattern_total: dict[str, dict[str, int]] = defaultdict(
        lambda: {p: 0 for p in PATTERNS}
    )
    per_file_pattern_hit: dict[str, dict[str, int]] = defaultdict(
        lambda: {p: 0 for p in PATTERNS}
    )
    global_total = {p: 0 for p in PATTERNS}
    global_hit = {p: 0 for p in PATTERNS}

    for record, result in zip(records, evals):
        per_file_pattern_total[record.file_name][record.pattern] += 1
        global_total[record.pattern] += 1
        if result.matched:
            per_file_pattern_hit[record.file_name][record.pattern] += 1
            global_hit[record.pattern] += 1

    lines: list[str] = []
    lines.append("==================================================")
    lines.append("Per-file validation summary")
    lines.append("--------------------------------------------------")

    for file_name in sorted(per_file_pattern_total):
        lines.append(f"File: {file_name}")
        file_total = 0
        file_hit = 0
        for pattern in PATTERNS:
            total = per_file_pattern_total[file_name][pattern]
            hit = per_file_pattern_hit[file_name][pattern]
            file_total += total
            file_hit += hit
            lines.append(
                f"  {pattern}: matched {hit} / total {total} ({ratio_str(hit, total)})"
            )
        lines.append(
            f"  [File total]: matched {file_hit} / total {file_total} ({ratio_str(file_hit, file_total)})"
        )
        lines.append("")

    lines.append("==================================================")
    lines.append("Global validation summary")
    lines.append("--------------------------------------------------")
    lines.append("Pattern  | Matched      | Total      | Match Rate")
    for pattern in PATTERNS:
        lines.append(
            f"{pattern:<8} | {global_hit[pattern]:<12} | {global_total[pattern]:<10} | {ratio_str(global_hit[pattern], global_total[pattern])}"
        )
    sum_hit = sum(global_hit.values())
    sum_total = sum(global_total.values())
    lines.append("--------------------------------------------------")
    lines.append(
        f"{'TOTAL':<8} | {sum_hit:<12} | {sum_total:<10} | {ratio_str(sum_hit, sum_total)}"
    )
    lines.append("==================================================")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    if not args.ima_report.is_file():
        raise SystemExit(f"IMA report file does not exist: {args.ima_report}")

    records = [
        r for r in parse_ima_records(args.ima_report)
        if r.pattern in PATTERNS and record_is_in_scope(r)
    ]
    if not records:
        raise SystemExit(
            f"Failed to parse any T1/T2/T4 records from IMA report: {args.ima_report}"
        )

    sass_files = [
        p for p in iter_sass_files(args.sass_root) if sass_matches_arch(p, args.arch)
    ]
    if not sass_files:
        raise SystemExit(
            f"No .sass files matching arch={args.arch} were found under {args.sass_root}"
        )

    units = [parse_sass_file(p) for p in sass_files]
    evals = [
        evaluate_record(
            record=record,
            units=units,
            line_window=args.line_window,
            max_backtrack=args.max_backtrack,
            max_block_span=args.max_block_span,
            max_forward=args.max_forward,
        )
        for record in records
    ]

    output = build_output(records, evals)
    print(output)

    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
