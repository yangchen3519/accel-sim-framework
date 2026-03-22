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
        help="Max backward writer search distance within one basic block.",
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

    for k in range(1, min(4, len(parts)) + 1):
        tail = parts[-k:]
        aliases.add("/".join(tail).lower())
        aliases.add("_".join(tail).lower())
    aliases.add(parts[-1].lower())
    return aliases


def ratio_str(hit: int, total: int) -> str:
    if total == 0:
        return "0.00%"
    return f"{hit * 100.0 / total:.2f}%"


def parse_ima_records(report_path: Path) -> list[IMARecord]:
    text = read_text_auto(report_path)
    csv_records = try_parse_ima_records_as_table(text, report_path.suffix.lower())
    if csv_records:
        return csv_records
    return parse_ima_records_plaintext(text)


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

        ordinal_by_file[file_name] += 1
        out.append(
            IMARecord(
                file_name=file_name,
                pattern=pattern,
                line_start=line_start,
                line_end=line_end,
                ordinal=ordinal_by_file[file_name],
                raw_text=str(row),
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
            ordinal_by_file[current_file] += 1
            records.append(
                IMARecord(
                    file_name=current_file,
                    pattern=pattern,
                    line_start=line_start,
                    line_end=line_end,
                    ordinal=ordinal_by_file[current_file],
                    raw_text=stripped,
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
    def __init__(self, unit: SassUnit, max_backtrack: int):
        self.unit = unit
        self.max_backtrack = max_backtrack
        self.trace_cache: dict[tuple[int, str, int], TraceInfo] = {}
        self.ldg_depth_cache: dict[int, int] = {}

    def find_prev_writer_same_block(self, start_idx: int, reg: str, block_id: int) -> int | None:
        scanned = 0
        for i in range(start_idx - 1, -1, -1):
            if scanned >= self.max_backtrack:
                break
            scanned += 1
            inst = self.unit.instructions[i]
            if inst.block_id != block_id:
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

        writer_idx = self.find_prev_writer_same_block(start_idx, reg, block_id)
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


def candidate_anchor_idxs(record: IMARecord, unit: SassUnit, line_window: int) -> tuple[list[int], int | None]:
    aliases = file_aliases(record.file_name)
    lo = max(1, record.line_start - max(0, line_window))
    hi = record.line_end + max(0, line_window)
    hit_scores: dict[int, int] = {}
    for alias in aliases:
        for line_no in range(lo, hi + 1):
            delta = line_distance(record, line_no)
            for idx in unit.line_index.get((alias, line_no), []):
                prev = hit_scores.get(idx)
                if prev is None or delta < prev:
                    hit_scores[idx] = delta
    if not hit_scores:
        return [], None
    anchor_idxs = sorted(
        hit_scores,
        key=lambda idx: (
            hit_scores[idx],
            line_distance(record, unit.instructions[idx].source_line),
            idx,
        ),
    )
    best_delta = min(hit_scores.values())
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
    max_forward: int,
) -> EvalResult:
    if not anchor_idxs:
        return EvalResult(False, "NO_LINE_ANCHOR", None, None, best_delta)

    analyzer = BlockDataFlow(unit, max_backtrack=max_backtrack)
    sinks = candidate_sink_ldgs(record, unit, anchor_idxs, max_forward=max_forward)
    if not sinks:
        return EvalResult(False, "NO_LDG_IN_CANDIDATE_BLOCKS", str(unit.path), None, best_delta)

    if record.pattern == "T1":
        for sink_idx in sinks:
            depth = analyzer.ldg_chain_depth(sink_idx)
            if depth >= 2:
                sink = unit.instructions[sink_idx]
                upstream = sorted(analyzer.upstream_loads(sink_idx))
                root = unit.instructions[upstream[0]] if upstream else None
                return EvalResult(
                    True,
                    "MATCH_T1",
                    str(unit.path),
                    sink.source_line,
                    best_delta,
                    sink.pc,
                    sink.opcode,
                    root.pc if root else None,
                    root.opcode if root else None,
                )
        return EvalResult(False, "NO_T1_CHAIN", str(unit.path), None, best_delta)

    if record.pattern == "T2":
        for sink_idx in sinks:
            depth = analyzer.ldg_chain_depth(sink_idx)
            if depth >= 3:
                sink = unit.instructions[sink_idx]
                upstream = sorted(analyzer.upstream_loads(sink_idx))
                root = unit.instructions[upstream[0]] if upstream else None
                return EvalResult(
                    True,
                    "MATCH_T2",
                    str(unit.path),
                    sink.source_line,
                    best_delta,
                    sink.pc,
                    sink.opcode,
                    root.pc if root else None,
                    root.opcode if root else None,
                )
        return EvalResult(False, "NO_T2_CHAIN", str(unit.path), None, best_delta)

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

    records = [r for r in parse_ima_records(args.ima_report) if r.pattern in PATTERNS]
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
