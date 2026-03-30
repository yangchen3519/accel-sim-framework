#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hierarchical AST-based IMA pattern scanner for CUDA `.cu` sources.

This script is self-contained. It starts from the same fast AST/provenance
scanner logic, but changes the final reporting policy so higher-tier patterns
absorb lower-tier ones:

- T4 absorbs its member T2/T1 hits
- T2/T4 absorb the immediate prefix T1 whose sink becomes the higher-tier
  source in the same local scope

Dependencies:
    Preferred:
        pip install tree-sitter tree-sitter-cpp

    Fallback:
        pip install "tree-sitter==0.20.1" tree-sitter-languages

Run:
    python ima_pattern_scanner_hierarchical.py /path/to/source/root

By default, this fast variant only analyzes CUDA compute functions
(`__global__` / `__device__`). Use `--include-host` to also scan host-side
functions in the `.cu` files.
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


SOURCE_EXTENSIONS = {".cu"}
TRACKED_ASSIGNMENT_NODES = {"assignment_expression", "init_declarator"}

PATTERN_LABELS = {
    1: "T1",
    2: "T2",
    3: "T3",
    4: "T4",
}

WRAPPER_NODE_TYPES = {
    "parenthesized_expression",
    "paren_expression",
    "expression_statement",
    "condition_clause",
}

CAST_LIKE_NODE_TYPES = {
    "cast_expression",
    "type_cast_expression",
    "sizeof_expression",
}

COMPUTE_MARKING_NODE_TYPES = {
    "binary_expression",
    "call_expression",
    "conditional_expression",
    "comma_expression",
}

AGGREGATE_ONLY_NODE_TYPES = {
    "argument_list",
    "initializer_list",
}

SIMPLE_LEAF_TYPES = {
    "identifier",
    "field_identifier",
    "namespace_identifier",
    "number_literal",
    "char_literal",
    "true",
    "false",
    "null",
    "this",
}

SCOPE_NODE_TYPES = {
    "compound_statement",
    "function_definition",
    "translation_unit",
}

# Exclude traversal/control buffers so the reported ratios focus on semantic
# target IMA accesses instead of iterator plumbing and shared scratch traffic.
OUT_OF_SCOPE_SINK_BASES = {
    "aj",
    "ap",
    "ax",
    "column_indices",
    "contri_bins",
    "dst_id",
    "dstdone",
    "frontier",
    "frontiers",
    "gather_offsets",
    "idx_map",
    "partial_counts",
    "partial_deltas",
    "partial_next",
    "partial_sums",
    "pos",
    "range_indices",
    "row_offsets",
    "scounts",
    "sdata",
    "sdeltas",
    "sh_counts",
    "sh_deltas",
    "snext",
    "srcsrc",
    "vertex_bins",
    "worklist",
}

OUT_OF_SCOPE_SINK_PREFIXES = (
    "partial_",
    "sh_",
)

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


@dataclass(frozen=True)
class PatternHit:
    pattern: int
    line_start: int
    line_end: int
    snippet: str
    scope_token: str | None = None
    mode: str = "in_scope"

    @property
    def line_label(self) -> str:
        if self.line_start == self.line_end:
            return f"L{self.line_start}"
        return f"L{self.line_start}-{self.line_end}"

    @property
    def detail_suffix(self) -> str:
        parts = [f"mode={self.mode}"]
        if self.scope_token:
            parts.append(f"scope={self.scope_token}")
        return " ".join(parts)


@dataclass(frozen=True)
class Provenance:
    source_access_text: str
    source_index_text: str
    source_memory_space: str
    source_line_start: int
    source_line_end: int
    chain_depth: int
    hop_count: int
    defined_var: str | None
    alias_chain: tuple[str, ...] = field(default_factory=tuple)
    has_compute: bool = False
    transformed_text: str | None = None

    @property
    def reuse_key(self) -> str:
        return "|".join(
            [
                self.source_access_text,
                self.transformed_text or "",
                "1" if self.has_compute else "0",
            ]
        )

    @property
    def via_text(self) -> str:
        if self.defined_var:
            return self.defined_var
        if self.transformed_text:
            return self.transformed_text
        return self.source_access_text


@dataclass(frozen=True)
class CandidateAccess:
    pattern: int
    line_start: int
    line_end: int
    snippet: str
    scope_key: tuple[str, int, int]
    reuse_key: str
    sink_memory_space: str
    mode: str = "in_scope"


@dataclass(frozen=True)
class ParsedSnippet:
    source: str
    sink: str
    via: str


Env = dict[str, tuple[Provenance, ...]]


class ParserUnavailableError(RuntimeError):
    pass


def parse_snippet(snippet: str) -> ParsedSnippet:
    try:
        left, via = snippet.rsplit(" via ", 1)
        source, sink = left.split(" -> ", 1)
    except ValueError:
        return ParsedSnippet("", "", "")
    return ParsedSnippet(source.strip(), sink.strip(), via.strip())


def candidate_key(cand: CandidateAccess) -> tuple:
    return (
        cand.pattern,
        cand.line_start,
        cand.line_end,
        cand.snippet,
        cand.scope_key,
        cand.reuse_key,
        cand.mode,
    )


def scope_token(scope_key: tuple[str, int, int]) -> str:
    return f"{scope_key[0]}:{scope_key[1]}:{scope_key[2]}"


def _load_cpp_language_from_languages_lib():
    try:
        import tree_sitter_languages
        from tree_sitter import Language
    except ImportError:
        return None

    base_dir = Path(tree_sitter_languages.__file__).resolve().parent
    for lib_name in ("languages.so", "languages.dylib", "languages.dll"):
        lib_path = base_dir / lib_name
        if not lib_path.exists():
            continue
        try:
            lib = ctypes.CDLL(str(lib_path))
            symbol = getattr(lib, "tree_sitter_cpp")
            symbol.restype = ctypes.c_void_p
            language_ptr = symbol()
            if not language_ptr:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                return Language(language_ptr)
        except Exception:
            continue
    return None


def load_cpp_language():
    tree_sitter_languages_error = None

    try:
        from tree_sitter_languages import get_language

        return get_language("cpp")
    except ImportError:
        pass
    except Exception as exc:
        fallback = _load_cpp_language_from_languages_lib()
        if fallback is not None:
            return fallback
        tree_sitter_languages_error = exc

    try:
        from tree_sitter import Language
        import tree_sitter_cpp

        capsule = tree_sitter_cpp.language()
        try:
            return Language(capsule)
        except TypeError:
            return capsule
    except ImportError as exc:
        if tree_sitter_languages_error is not None:
            raise ParserUnavailableError(
                "Failed to load C++ grammar from tree_sitter_languages "
                f"(incompatible API: {tree_sitter_languages_error}). "
                "Fallback package tree_sitter_cpp is also unavailable."
            ) from exc
        raise ParserUnavailableError(
            "Tree-sitter packages are missing. "
            "Install either `tree-sitter` + `tree-sitter-cpp`, "
            "or `tree-sitter==0.20.1` + `tree-sitter-languages`."
        ) from exc
    except Exception as exc:
        raise ParserUnavailableError(
            f"Failed to load C++ grammar from tree_sitter_cpp: {exc}"
        ) from exc


def build_parser():
    try:
        from tree_sitter import Parser
    except ImportError as exc:
        raise ParserUnavailableError(
            "The `tree_sitter` Python package is required."
        ) from exc

    language = load_cpp_language()
    parser = Parser()
    if hasattr(parser, "language"):
        parser.language = language
    else:
        parser.set_language(language)
    return parser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast scanner for semantic CUDA IMA patterns."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Root directory to recursively scan.",
    )
    parser.add_argument(
        "--max-alias-depth",
        type=int,
        default=4,
        help="Maximum number of shallow aliases to follow in one scope.",
    )
    parser.add_argument(
        "--include-host",
        action="store_true",
        help="Also analyze host-side functions. Default scans only __global__/__device__ functions.",
    )
    parser.add_argument(
        "--include-out-of-scope",
        action="store_true",
        help="Keep iterator/control-chain accesses in the report for debugging.",
    )
    parser.add_argument(
        "--debug-memory-space",
        action="store_true",
        help="Print source/sink memory-space resolution for suspicious shared/local IMA candidates.",
    )
    return parser.parse_args()


def iter_source_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS:
            yield path


def display_file_name(root: Path, path: Path) -> str:
    relative = path.relative_to(root)
    if len(relative.parts) >= 2:
        return f"{relative.parts[-2]}_{path.name}"
    return path.name


class FileAnalyzer:
    def __init__(
        self,
        path: Path,
        parser,
        scan_root: Path,
        max_alias_depth: int,
        include_host: bool,
        include_out_of_scope: bool,
        debug_memory_space: bool = False,
        analyzer_cache: dict[Path, "FileAnalyzer"] | None = None,
    ):
        self.path = path
        self.parser = parser
        self.scan_root = scan_root
        self.source = path.read_bytes()
        self.tree = parser.parse(self.source)
        self.root = self.tree.root_node
        self.max_alias_depth = max_alias_depth
        self.include_host = include_host
        self.include_out_of_scope = include_out_of_scope
        self.debug_memory_space = debug_memory_space
        self.analyzer_cache = analyzer_cache if analyzer_cache is not None else {}

        self._contains_subscript_cache: dict[tuple[int, int, str], bool] = {}
        self._pure_chain_depth_cache: dict[tuple[int, int, str], int] = {}
        self._subscript_descendants_cache: dict[tuple[int, int, str], tuple] = {}
        self._function_index: dict[str, list[tuple["FileAnalyzer", object]]] | None = None
        self._function_return_cache: dict[tuple[int, int], tuple[Provenance, ...]] = {}
        self._function_params_cache: dict[tuple[int, int], list[str]] = {}
        self._function_param_info_cache: dict[
            tuple[int, int], list[tuple[str, str | None]]
        ] = {}
        self._function_owner_cache: dict[tuple[int, int], str | None] = {}
        self._memory_space_cache: dict[tuple[int, int, str], str] = {}
        self._include_analyzers: list["FileAnalyzer"] | None = None

        self.analyzer_cache[self.path.resolve()] = self

    def node_key(self, node) -> tuple[int, int, str]:
        return (node.start_byte, node.end_byte, node.type)

    def named_children(self, node) -> list:
        return [child for child in node.named_children]

    def first_named_child(self, node):
        children = self.named_children(node)
        return children[0] if children else None

    def node_text(self, node) -> str:
        return self.source[node.start_byte : node.end_byte].decode(
            "utf-8", errors="ignore"
        )

    def compact_text(self, node) -> str:
        return " ".join(self.node_text(node).split())

    def normalize_access_base(self, text: str) -> str:
        prefix = text.split("[", 1)[0].strip()
        for sep in ("->", ".", "::"):
            prefix = prefix.split(sep)[-1]
        return prefix.strip("&*() ").lower()

    def resolve_local_include(self, include_name: str) -> Path | None:
        candidate = (self.path.parent / include_name).resolve()
        if candidate.exists():
            return candidate

        matches = list(self.scan_root.rglob(Path(include_name).name))
        if len(matches) == 1:
            return matches[0].resolve()

        exact_matches = [path.resolve() for path in matches if path.as_posix().endswith(include_name)]
        if len(exact_matches) == 1:
            return exact_matches[0]
        return None

    def local_include_paths(self) -> list[Path]:
        includes: list[Path] = []
        source_text = self.source.decode("utf-8", errors="ignore")
        for match in INCLUDE_RE.finditer(source_text):
            include_path = self.resolve_local_include(match.group(1))
            if include_path is not None:
                includes.append(include_path)
        return includes

    def include_analyzers(self) -> list["FileAnalyzer"]:
        if self._include_analyzers is not None:
            return self._include_analyzers

        analyzers: list[FileAnalyzer] = []
        for include_path in self.local_include_paths():
            cached = self.analyzer_cache.get(include_path)
            if cached is not None:
                analyzers.append(cached)
                continue
            try:
                analyzers.append(
                    FileAnalyzer(
                        include_path,
                        self.parser,
                        self.scan_root,
                        self.max_alias_depth,
                        include_host=True,
                        include_out_of_scope=self.include_out_of_scope,
                        debug_memory_space=self.debug_memory_space,
                        analyzer_cache=self.analyzer_cache,
                    )
                )
            except OSError:
                continue
        self._include_analyzers = analyzers
        return analyzers

    def build_function_index(self) -> dict[str, list[tuple["FileAnalyzer", object]]]:
        if self._function_index is not None:
            return self._function_index

        index: dict[str, list[tuple[FileAnalyzer, object]]] = defaultdict(list)
        self._function_index = index
        for function_node in self.find_function_definitions():
            name = self.extract_function_name(function_node)
            index[name].append((self, function_node))
        for include_analyzer in self.include_analyzers():
            for name, matches in include_analyzer.build_function_index().items():
                index[name].extend(matches)
        return index

    def unwrap_expression(self, node):
        current = node
        while current is not None:
            if current.type in WRAPPER_NODE_TYPES:
                current = self.first_named_child(current)
                continue

            if current.type in CAST_LIKE_NODE_TYPES:
                expr_children = [
                    child
                    for child in self.named_children(current)
                    if "type" not in child.type and child.type != "type_descriptor"
                ]
                current = expr_children[-1] if expr_children else current
                continue

            break
        return current

    def find_descendants_of_type(self, node, wanted_type: str) -> list:
        result = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == wanted_type:
                result.append(current)
            stack.extend(reversed(self.named_children(current)))
        return result

    def subscript_descendants(self, node) -> tuple:
        key = self.node_key(node)
        if key in self._subscript_descendants_cache:
            return self._subscript_descendants_cache[key]
        found = tuple(self.find_descendants_of_type(node, "subscript_expression"))
        self._subscript_descendants_cache[key] = found
        return found

    def contains_subscript(self, node) -> bool:
        if node is None:
            return False

        key = self.node_key(node)
        if key in self._contains_subscript_cache:
            return self._contains_subscript_cache[key]

        current = self.unwrap_expression(node)
        if current is None:
            self._contains_subscript_cache[key] = False
            return False

        if current.type == "subscript_expression":
            self._contains_subscript_cache[key] = True
            return True

        for child in self.named_children(current):
            if self.contains_subscript(child):
                self._contains_subscript_cache[key] = True
                return True

        self._contains_subscript_cache[key] = False
        return False

    def is_simple_leaf_index(self, node) -> bool:
        current = self.unwrap_expression(node)
        if current is None:
            return False

        if current.type in SIMPLE_LEAF_TYPES:
            return True

        if current.type in {
            "field_expression",
            "qualified_identifier",
            "scoped_identifier",
            "template_function",
        }:
            return not self.contains_subscript(current)

        return False

    def pure_chain_depth(self, node) -> int:
        if node is None:
            return 0

        key = self.node_key(node)
        if key in self._pure_chain_depth_cache:
            return self._pure_chain_depth_cache[key]

        current = self.unwrap_expression(node)
        if current is None or current.type != "subscript_expression":
            self._pure_chain_depth_cache[key] = 0
            return 0

        idx = self.get_index_node(current)
        if idx is None:
            self._pure_chain_depth_cache[key] = 0
            return 0

        idx_unwrapped = self.unwrap_expression(idx)
        if idx_unwrapped is None:
            self._pure_chain_depth_cache[key] = 0
            return 0

        if idx_unwrapped.type == "subscript_expression":
            inner_depth = self.pure_chain_depth(idx_unwrapped)
            depth = 1 + inner_depth if inner_depth > 0 else 0
            self._pure_chain_depth_cache[key] = depth
            return depth

        depth = 1 if self.is_simple_leaf_index(idx_unwrapped) else 0
        self._pure_chain_depth_cache[key] = depth
        return depth

    def get_array_node(self, subscript_node):
        return (
            subscript_node.child_by_field_name("argument")
            or subscript_node.child_by_field_name("array")
            or (
                self.named_children(subscript_node)[0]
                if self.named_children(subscript_node)
                else None
            )
        )

    def get_index_node(self, subscript_node):
        idx = subscript_node.child_by_field_name("index")
        if idx is None and len(self.named_children(subscript_node)) >= 2:
            idx = self.named_children(subscript_node)[1]

        idx = self.unwrap_expression(idx) if idx is not None else None
        if idx is not None and idx.type == "subscript_argument_list":
            args = self.named_children(idx)
            idx = self.unwrap_expression(args[0]) if args else None
        return idx

    def extract_identifier_name(self, node) -> str | None:
        current = self.unwrap_expression(node)
        if current is None:
            return None

        if current.type in {"identifier", "field_identifier", "namespace_identifier"}:
            return self.node_text(current)

        if current.type in {
            "qualified_identifier",
            "scoped_identifier",
            "field_expression",
            "pointer_expression",
            "template_function",
        }:
            text = self.compact_text(current)
            return text or None

        if current.type in {
            "reference_declarator",
            "pointer_declarator",
            "parenthesized_declarator",
            "array_declarator",
            "function_declarator",
        }:
            for child in self.named_children(current):
                name = self.extract_identifier_name(child)
                if name:
                    return name
        return None

    def extract_callee_name(self, node) -> str | None:
        raw_name = self.extract_identifier_name(node)
        if not raw_name:
            return None
        for sep in ("->", ".", "::"):
            raw_name = raw_name.split(sep)[-1]
        return raw_name.strip("&*() ") or None

    def normalize_type_name(self, text: str) -> str | None:
        compact = " ".join(text.replace("*", " ").replace("&", " ").split())
        if not compact:
            return None
        tokens = re.findall(r"[A-Za-z_]\w*(?:::\w+)*", compact)
        ignored = {
            "const",
            "volatile",
            "typename",
            "struct",
            "class",
            "__restrict__",
            "__device__",
            "__host__",
        }
        candidates = [token for token in tokens if token not in ignored]
        if not candidates:
            return None
        return candidates[-1].split("::")[-1]

    def declared_type_for_name(self, node, var_name: str) -> str | None:
        text = self.compact_text(node)
        if "=" in text:
            text = text.split("=", 1)[0].strip()
        match = re.search(rf"\b{re.escape(var_name)}\b", text)
        if match is None:
            return None
        return self.normalize_type_name(text[: match.start()])

    def declaration_names_from_text(self, node) -> list[str]:
        text = self.compact_text(node).rstrip(";")
        if not text:
            return []

        flattened: list[str] = []
        brace_depth = 0
        for ch in text:
            if ch == "{":
                brace_depth += 1
                if brace_depth == 1:
                    flattened.append(" ")
                continue
            if ch == "}":
                if brace_depth > 0:
                    brace_depth -= 1
                    if brace_depth == 0:
                        flattened.append(" ")
                continue
            if brace_depth == 0:
                flattened.append(ch)

        names: list[str] = []
        for part in "".join(flattened).split(","):
            declarator_text = part.split("=", 1)[0].strip()
            if not declarator_text:
                continue
            match = re.search(
                r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$",
                declarator_text,
            )
            if match:
                names.append(match.group(1))
        return names

    def identifier_names_in_declaration(self, node) -> list[str]:
        names: list[str] = []
        for child in self.named_children(node):
            if child.type == "init_declarator":
                declarator = child.child_by_field_name("declarator")
                if declarator is None:
                    grand_children = self.named_children(child)
                    declarator = grand_children[0] if grand_children else None
                name = self.extract_identifier_name(declarator) if declarator else None
                if name:
                    names.append(name)

        if names:
            return names

        for child in self.named_children(node):
            if "declarator" in child.type:
                name = self.extract_identifier_name(child)
                if name:
                    names.append(name)
        if names:
            return names

        text_names = self.declaration_names_from_text(node)
        if text_names:
            return text_names

        bare_identifiers = [
            self.node_text(child)
            for child in self.named_children(node)
            if child.type in {"identifier", "field_identifier"}
        ]
        if bare_identifiers:
            return [bare_identifiers[-1]]
        return names

    def declaration_has_shared_specifier(self, node) -> bool:
        text = self.compact_text(node)
        return "__shared__" in text or "shared" in text.split()

    def emit_declaration_space_debug(
        self, node, names: list[str], space: str
    ) -> None:
        if not self.debug_memory_space:
            return
        text = self.compact_text(node)
        if "__shared__" not in text:
            return
        print(
            "DEBUG_DECL_SPACE"
            f" file={self.path.name}"
            f" line={node.start_point[0] + 1}"
            f" space={space}"
            f" names={names}"
            f" decl={text}"
        )

    def function_parameters(self, function_node) -> list[str]:
        key = (function_node.start_byte, function_node.end_byte)
        if key in self._function_params_cache:
            return self._function_params_cache[key]

        params = [name for name, _ in self.function_parameter_info(function_node)]
        self._function_params_cache[key] = params
        return params

    def function_parameter_info(
        self, function_node
    ) -> list[tuple[str, str | None]]:
        key = (function_node.start_byte, function_node.end_byte)
        if key in self._function_param_info_cache:
            return self._function_param_info_cache[key]

        declarator = function_node.child_by_field_name("declarator")
        if declarator is None:
            for child in self.named_children(function_node):
                if "declarator" in child.type:
                    declarator = child
                    break

        params: list[tuple[str, str | None]] = []
        if declarator is not None:
            for param in self.find_descendants_of_type(declarator, "parameter_declaration"):
                names = self.identifier_names_in_declaration(param)
                if names:
                    name = names[-1]
                    params.append((name, self.declared_type_for_name(param, name)))

        self._function_param_info_cache[key] = params
        return params

    def declaration_type_map_for_scope(self, scope_node) -> dict[str, str]:
        mapping: dict[str, str] = {}
        stack = [scope_node]
        while stack:
            current = stack.pop()
            if current.type == "declaration":
                for name in self.identifier_names_in_declaration(current):
                    declared_type = self.declared_type_for_name(current, name)
                    if declared_type:
                        mapping.setdefault(name, declared_type)
                continue

            if current.type in {"lambda_expression", "function_definition"} and current is not scope_node:
                continue

            stack.extend(reversed(self.named_children(current)))
        return mapping

    def visible_variable_type_map(self, node) -> dict[str, str]:
        mapping: dict[str, str] = {}
        current = node
        while current is not None:
            if current.type == "function_definition":
                for param_name, param_type in self.function_parameter_info(current):
                    if param_name and param_type:
                        mapping.setdefault(param_name, param_type)
                break

            if current.type == "compound_statement":
                local_map = self.declaration_type_map_for_scope(current)
                for name, declared_type in local_map.items():
                    mapping.setdefault(name, declared_type)

            current = current.parent
        return mapping

    def function_owner_name(self, function_node) -> str | None:
        key = (function_node.start_byte, function_node.end_byte)
        if key in self._function_owner_cache:
            return self._function_owner_cache[key]

        current = function_node.parent
        while current is not None:
            if current.type in {"class_specifier", "struct_specifier"}:
                name_node = current.child_by_field_name("name")
                if name_node is None:
                    for child in self.named_children(current):
                        if child.type in {
                            "type_identifier",
                            "identifier",
                            "qualified_identifier",
                            "scoped_identifier",
                        }:
                            name_node = child
                            break
                owner = self.extract_identifier_name(name_node) if name_node is not None else None
                owner = self.normalize_type_name(owner or "")
                self._function_owner_cache[key] = owner
                return owner
            current = current.parent

        self._function_owner_cache[key] = None
        return None

    def call_receiver_type(self, call_node) -> str | None:
        callee = call_node.child_by_field_name("function")
        current = self.unwrap_expression(callee)
        if current is None:
            return None

        receiver = None
        if current.type in {"field_expression", "pointer_expression"}:
            receiver = current.child_by_field_name("argument")
            if receiver is None:
                children = self.named_children(current)
                receiver = children[0] if len(children) >= 2 else None
        elif current.type in {"qualified_identifier", "scoped_identifier"}:
            raw_name = self.extract_identifier_name(current)
            if raw_name and "::" in raw_name:
                return self.normalize_type_name(raw_name.rsplit("::", 1)[0])

        receiver = self.unwrap_expression(receiver)
        if receiver is None:
            return None

        receiver_name = self.extract_identifier_name(receiver)
        if receiver_name:
            visible_types = self.visible_variable_type_map(receiver)
            declared_type = visible_types.get(receiver_name)
            if declared_type:
                return self.normalize_type_name(declared_type)

        return self.normalize_type_name(self.compact_text(receiver))

    def declaration_space_map_for_scope(self, scope_node) -> dict[str, str]:
        mapping: dict[str, str] = {}
        stack = [scope_node]
        while stack:
            current = stack.pop()
            if current.type == "declaration":
                space = (
                    "shared"
                    if self.declaration_has_shared_specifier(current)
                    else "local"
                )
                names = self.identifier_names_in_declaration(current)
                self.emit_declaration_space_debug(current, names, space)
                for name in names:
                    mapping.setdefault(name, space)
                continue

            if current.type in {"lambda_expression", "function_definition"} and current is not scope_node:
                continue

            stack.extend(reversed(self.named_children(current)))
        return mapping

    def visible_memory_space_map(self, node) -> dict[str, str]:
        mapping: dict[str, str] = {}
        current = node
        while current is not None:
            if current.type == "function_definition":
                for param_name in self.function_parameters(current):
                    mapping.setdefault(param_name, "global")
                break

            if current.type == "compound_statement":
                local_map = self.declaration_space_map_for_scope(current)
                for name, space in local_map.items():
                    mapping.setdefault(name, space)

            current = current.parent
        return mapping

    def access_root_name(self, node) -> str | None:
        current = self.unwrap_expression(node)
        if current is None:
            return None

        if current.type in {"identifier", "field_identifier", "namespace_identifier"}:
            return self.node_text(current)

        if current.type == "subscript_expression":
            return self.access_root_name(self.get_array_node(current))

        if current.type in {"field_expression", "pointer_expression"}:
            base = current.child_by_field_name("argument")
            if base is None:
                children = self.named_children(current)
                base = children[0] if children else None
            return self.access_root_name(base)

        if current.type in {"qualified_identifier", "scoped_identifier"}:
            text = self.compact_text(current)
            if "::" in text:
                return text.split("::", 1)[0].strip()
            return text or None

        if current.type == "template_function":
            children = self.named_children(current)
            return self.access_root_name(children[0]) if children else None

        return self.extract_identifier_name(current)

    def access_root_name_from_text(self, text: str) -> str | None:
        compact = " ".join(text.split()).strip()
        if not compact:
            return None

        while compact.startswith("(") and compact.endswith(")"):
            inner = compact[1:-1].strip()
            if not inner:
                break
            compact = inner

        compact = compact.lstrip("&*")
        for sep in ("[", "->", ".", "::"):
            if sep in compact:
                compact = compact.split(sep, 1)[0]
        root = compact.strip("&*() ")
        return root or None

    def infer_memory_space_from_access_text(self, access_text: str, context_node) -> str:
        root_name = self.access_root_name_from_text(access_text)
        if root_name:
            visible = self.visible_memory_space_map(context_node)
            if root_name in visible:
                return visible[root_name]
        return "global"

    def infer_memory_space(self, node) -> str:
        if node is None:
            return "unknown"

        key = self.node_key(node)
        if key in self._memory_space_cache:
            return self._memory_space_cache[key]

        current = self.unwrap_expression(node)
        if current is None:
            self._memory_space_cache[key] = "unknown"
            return "unknown"

        if current.type == "subscript_expression":
            base_node = self.get_array_node(current)
            space = self.infer_memory_space(base_node)
            self._memory_space_cache[key] = space
            return space

        if current.type in {"field_expression", "pointer_expression"}:
            base_node = current.child_by_field_name("argument")
            if base_node is None:
                children = self.named_children(current)
                base_node = children[0] if children else None
            space = self.infer_memory_space(base_node)
            self._memory_space_cache[key] = space
            return space

        if current.type in {
            "identifier",
            "field_identifier",
            "qualified_identifier",
            "scoped_identifier",
            "field_expression",
            "pointer_expression",
            "template_function",
        }:
            name = self.access_root_name(current)
            if name:
                visible = self.visible_memory_space_map(current)
                if name in visible:
                    self._memory_space_cache[key] = visible[name]
                    return visible[name]

        if current.type == "call_expression":
            self._memory_space_cache[key] = "global"
            return "global"

        self._memory_space_cache[key] = "global"
        return "global"

    def provenance_from_subscript(
        self,
        node,
        env: Env,
        defined_var: str | None,
        has_compute: bool = False,
        transformed_text: str | None = None,
    ) -> Provenance | None:
        if node is None or node.type != "subscript_expression":
            return None

        index_node = self.get_index_node(node)
        if index_node is None:
            return None

        upstream = self.resolve_expr_provenances(index_node, env)
        upstream_hop = max((p.hop_count for p in upstream), default=0)

        return Provenance(
            source_access_text=self.compact_text(node),
            source_index_text=self.compact_text(index_node),
            source_memory_space=self.infer_memory_space(node),
            source_line_start=node.start_point[0] + 1,
            source_line_end=node.end_point[0] + 1,
            chain_depth=self.pure_chain_depth(node),
            hop_count=1 + upstream_hop,
            defined_var=defined_var,
            alias_chain=(defined_var,) if defined_var else tuple(),
            has_compute=has_compute,
            transformed_text=transformed_text,
        )

    def dedupe_provenances(self, items: Iterable[Provenance]) -> tuple[Provenance, ...]:
        seen: set[Provenance] = set()
        ordered: list[Provenance] = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            ordered.append(item)
        return tuple(ordered)

    def clone_env(self, env: Env) -> Env:
        return {name: tuple(values) for name, values in env.items()}

    def add_env_provenances(self, env: Env, var_name: str, items: Iterable[Provenance]) -> None:
        merged = self.dedupe_provenances((*env.get(var_name, tuple()), *tuple(items)))
        if merged:
            env[var_name] = merged
        else:
            env.pop(var_name, None)

    def merge_env_into(self, parent: Env, child: Env) -> None:
        for var_name, candidates in child.items():
            self.add_env_provenances(parent, var_name, candidates)

    def mark_provenances_computed(
        self, provenances: Iterable[Provenance], expr_node
    ) -> tuple[Provenance, ...]:
        expr_text = self.compact_text(expr_node)
        marked = []
        for prov in provenances:
            marked.append(
                Provenance(
                    source_access_text=prov.source_access_text,
                    source_index_text=prov.source_index_text,
                    source_memory_space=prov.source_memory_space,
                    source_line_start=prov.source_line_start,
                    source_line_end=prov.source_line_end,
                    chain_depth=prov.chain_depth,
                    hop_count=prov.hop_count,
                    defined_var=prov.defined_var,
                    alias_chain=prov.alias_chain,
                    has_compute=True,
                    transformed_text=expr_text,
                )
            )
        return self.dedupe_provenances(marked)

    def resolve_expr_provenances(self, node, env: Env) -> tuple[Provenance, ...]:
        current = self.unwrap_expression(node)
        if current is None:
            return tuple()

        if current.type in {"identifier", "field_identifier"}:
            return env.get(self.node_text(current), tuple())

        if current.type == "subscript_expression":
            direct = self.provenance_from_subscript(current, env, defined_var=None)
            return (direct,) if direct is not None else tuple()

        if current.type == "call_expression":
            resolved = self.resolve_call_expression_provenances(current, env)
            if resolved:
                return resolved
            collected: list[Provenance] = []
            for child in self.named_children(current):
                collected.extend(self.resolve_expr_provenances(child, env))
            return self.mark_provenances_computed(collected, current)

        if current.type == "update_expression":
            child = self.first_named_child(current)
            if child is None:
                return tuple()
            return self.mark_provenances_computed(
                self.resolve_expr_provenances(child, env), current
            )

        if current.type == "unary_expression":
            child = self.first_named_child(current)
            return self.resolve_expr_provenances(child, env) if child else tuple()

        if current.type in AGGREGATE_ONLY_NODE_TYPES:
            collected: list[Provenance] = []
            for child in self.named_children(current):
                collected.extend(self.resolve_expr_provenances(child, env))
            return self.dedupe_provenances(collected)

        if current.type in COMPUTE_MARKING_NODE_TYPES:
            collected: list[Provenance] = []
            for child in self.named_children(current):
                collected.extend(self.resolve_expr_provenances(child, env))
            return self.mark_provenances_computed(collected, current)

        return tuple()

    def resolve_call_expression_provenances(self, call_node, env: Env) -> tuple[Provenance, ...]:
        resolved = self.resolve_called_function(call_node)
        if resolved is None:
            return tuple()
        function_analyzer, function_node = resolved

        args_node = call_node.child_by_field_name("arguments")
        arg_nodes = self.named_children(args_node) if args_node is not None else []
        param_names = function_analyzer.function_parameters(function_node)
        if not param_names or len(arg_nodes) != len(param_names):
            return tuple()

        call_env: Env = {}
        for param_name, arg_node in zip(param_names, arg_nodes):
            arg_provs = self.resolve_expr_provenances(arg_node, env)
            if not arg_provs:
                continue
            rebased = [self.rebased_provenance(base=prov, new_var=param_name) for prov in arg_provs]
            self.add_env_provenances(call_env, param_name, rebased)

        returned = function_analyzer.collect_function_return_provenances(
            function_node, call_env
        )
        if not returned:
            return tuple()
        # A successfully inlined accessor/forwarder should preserve the callee's
        # original pattern tier instead of being upgraded to T3 just because it
        # crossed a call boundary. Real compute inside the callee is already
        # reflected in the returned provenance itself.
        return self.dedupe_provenances(returned)

    def resolve_called_function(self, call_node):
        callee = call_node.child_by_field_name("function")
        callee_name = self.extract_callee_name(callee) if callee is not None else None
        if not callee_name:
            named = self.named_children(call_node)
            callee_name = self.extract_callee_name(named[0]) if named else None
        if not callee_name:
            return None

        matches = self.build_function_index().get(callee_name, [])
        if not matches:
            return None

        args_node = call_node.child_by_field_name("arguments")
        arg_count = len(self.named_children(args_node)) if args_node is not None else 0
        arity_matches = [
            match
            for match in matches
            if len(match[0].function_parameters(match[1])) == arg_count
        ]
        if arity_matches:
            matches = arity_matches

        receiver_type = self.call_receiver_type(call_node)
        if receiver_type:
            owner_matches = [
                match
                for match in matches
                if match[0].function_owner_name(match[1]) == receiver_type
            ]
            if owner_matches:
                matches = owner_matches

        if len(matches) != 1:
            return None
        return matches[0]

    def collect_function_return_provenances(
        self, function_node, env: Env
    ) -> tuple[Provenance, ...]:
        body = function_node.child_by_field_name("body")
        if body is None:
            for child in self.named_children(function_node):
                if child.type == "compound_statement":
                    body = child
                    break
        if body is None:
            return tuple()

        cache_key = (function_node.start_byte, function_node.end_byte)
        if not env and cache_key in self._function_return_cache:
            return self._function_return_cache[cache_key]

        local_env = self.clone_env(env)
        returns: list[Provenance] = []
        self.analyze_compound_statement(body, local_env, return_collector=returns)
        deduped = self.dedupe_provenances(returns)
        if not env:
            self._function_return_cache[cache_key] = deduped
        return deduped

    def rebased_provenance(self, base: Provenance, new_var: str) -> Provenance:
        if self.max_alias_depth > 0:
            alias_chain = tuple(
                list(base.alias_chain)[-self.max_alias_depth + 1 :] + [new_var]
            )
        else:
            alias_chain = tuple()

        return Provenance(
            source_access_text=base.source_access_text,
            source_index_text=base.source_index_text,
            source_memory_space=base.source_memory_space,
            source_line_start=base.source_line_start,
            source_line_end=base.source_line_end,
            chain_depth=base.chain_depth,
            hop_count=base.hop_count,
            defined_var=new_var,
            alias_chain=alias_chain,
            has_compute=base.has_compute,
            transformed_text=base.transformed_text,
        )

    def assignment_target_name(self, node) -> str | None:
        current = self.unwrap_expression(node)
        if current is None:
            return None
        if current.type in {"identifier", "field_identifier"}:
            return self.node_text(current)
        return None

    def classify_pattern(self, provenance: Provenance) -> int:
        if provenance.has_compute:
            return 3
        if provenance.hop_count >= 2:
            return 2
        return 1

    def classify_scope_mode(self, source_text: str, sink_text: str) -> str:
        sink_base = self.normalize_access_base(sink_text)
        source_base = self.normalize_access_base(source_text)

        if not sink_base:
            return "in_scope"

        if sink_base in OUT_OF_SCOPE_SINK_BASES:
            return "out_of_scope"

        if sink_base.startswith(OUT_OF_SCOPE_SINK_PREFIXES):
            return "out_of_scope"

        # CSR/edge-list iterator chains are useful provenance, but they
        # should not dominate the semantic target-access ratios.
        if sink_base in {"row_offsets", "ap"}:
            return "out_of_scope"
        if sink_base in {"column_indices", "aj", "ax"}:
            return "out_of_scope"

        # Shared/binning scratch writes are implementation artifacts rather
        # than the final graph/data-array target accesses we want to compare
        # against SASS.
        if source_base in {"range_indices", "vertex_bins"} and sink_base in {
            "idx_map",
            "partial_counts",
            "partial_deltas",
            "partial_next",
            "partial_sums",
            "sdata",
            "scounts",
            "sdeltas",
            "snext",
        }:
            return "out_of_scope"

        return "in_scope"

    def nearest_scope_key(self, node) -> tuple[str, int, int]:
        parent = node.parent
        while parent is not None:
            if parent.type in SCOPE_NODE_TYPES:
                return (parent.type, parent.start_byte, parent.end_byte)
            parent = parent.parent
        return ("translation_unit", self.root.start_byte, self.root.end_byte)

    def build_candidate(self, sink_node, provenance: Provenance) -> CandidateAccess:
        sink_text = self.compact_text(sink_node)
        line_start = min(provenance.source_line_start, sink_node.start_point[0] + 1)
        line_end = max(provenance.source_line_end, sink_node.end_point[0] + 1)
        snippet = (
            f"{provenance.source_access_text} -> {sink_text} via {provenance.via_text}"
        )
        sink_space = self.infer_memory_space_from_access_text(sink_text, sink_node)
        return CandidateAccess(
            pattern=self.classify_pattern(provenance),
            line_start=line_start,
            line_end=line_end,
            snippet=snippet,
            scope_key=self.nearest_scope_key(sink_node),
            reuse_key=provenance.reuse_key,
            sink_memory_space=sink_space,
            mode=self.classify_scope_mode(provenance.source_access_text, sink_text),
        )

    def should_debug_memory_space(self, source_text: str, sink_text: str) -> bool:
        if not self.debug_memory_space:
            return False
        combined = f"{source_text} {sink_text}"
        return "nps." in combined or "_np_closure[" in combined

    def emit_memory_space_debug(
        self,
        source_text: str,
        sink_text: str,
        source_space: str,
        sink_space: str,
        sink_node,
    ) -> None:
        source_root = self.access_root_name_from_text(source_text) or "<none>"
        sink_root = self.access_root_name_from_text(sink_text) or "<none>"
        line = sink_node.start_point[0] + 1
        print(
            "DEBUG_MEMORY_SPACE"
            f" file={self.path.name}"
            f" line={line}"
            f" source={source_text}"
            f" source_root={source_root}"
            f" source_space={source_space}"
            f" sink={sink_text}"
            f" sink_root={sink_root}"
            f" sink_space={sink_space}"
        )

    def is_nested_inside_parent_index(self, node) -> bool:
        parent = node.parent
        while parent is not None:
            if parent.type == "subscript_expression":
                parent_idx = self.get_index_node(parent)
                if parent_idx is not None:
                    if (
                        parent_idx.start_byte <= node.start_byte
                        and node.end_byte <= parent_idx.end_byte
                    ):
                        return True
            parent = parent.parent
        return False

    def collect_sink_candidates(self, expr_node, env: Env) -> list[CandidateAccess]:
        candidates: list[CandidateAccess] = []
        for subscript in self.subscript_descendants(expr_node):
            if self.is_nested_inside_parent_index(subscript):
                continue

            sink_index_node = self.get_index_node(subscript)
            if sink_index_node is None:
                continue

            provenances = self.resolve_expr_provenances(sink_index_node, env)
            for prov in provenances:
                sink_text = self.compact_text(subscript)
                source_space = self.infer_memory_space_from_access_text(
                    prov.source_access_text, subscript
                )
                candidate = self.build_candidate(subscript, prov)
                if self.should_debug_memory_space(prov.source_access_text, sink_text):
                    self.emit_memory_space_debug(
                        prov.source_access_text,
                        sink_text,
                        source_space,
                        candidate.sink_memory_space,
                        subscript,
                    )
                if source_space != "global":
                    continue
                if candidate.sink_memory_space != "global":
                    continue
                if candidate.mode != "in_scope" and not self.include_out_of_scope:
                    continue
                candidates.append(candidate)

        return self.dedupe_candidates(candidates)

    def dedupe_candidates(self, candidates: list[CandidateAccess]) -> list[CandidateAccess]:
        def rank(pattern: int) -> int:
            return {1: 1, 2: 2, 3: 3}.get(pattern, 0)

        best: dict[tuple, CandidateAccess] = {}
        for cand in candidates:
            key = (
                cand.line_start,
                cand.line_end,
                cand.snippet,
                cand.scope_key,
                cand.reuse_key,
            )
            prev = best.get(key)
            if prev is None or rank(cand.pattern) > rank(prev.pattern):
                best[key] = cand
        return list(best.values())

    def collect_from_expression_node(self, expr_node, env: Env) -> list[CandidateAccess]:
        if expr_node is None:
            return []
        return self.collect_sink_candidates(expr_node, env)

    def handle_assignment_like(self, node, env: Env) -> list[CandidateAccess]:
        candidates: list[CandidateAccess] = []

        if node.type == "init_declarator":
            declarator = node.child_by_field_name("declarator")
            value = node.child_by_field_name("value")
            if declarator is None:
                children = self.named_children(node)
                declarator = children[0] if children else None
                value = children[-1] if len(children) > 1 else None

            candidates.extend(self.collect_from_expression_node(value, env))

            target_name = self.extract_identifier_name(declarator) if declarator else None
            if target_name:
                if value is None:
                    env.pop(target_name, None)
                else:
                    provenances = self.resolve_expr_provenances(value, env)
                    if not provenances:
                        env.pop(target_name, None)
                    else:
                        rebased = [
                            self.rebased_provenance(base=p, new_var=target_name)
                            for p in provenances
                        ]
                        self.add_env_provenances(env, target_name, rebased)
            return self.dedupe_candidates(candidates)

        if node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if left is None or right is None:
                children = self.named_children(node)
                if len(children) >= 2:
                    left, right = children[0], children[-1]

            candidates.extend(self.collect_from_expression_node(right, env))

            target_name = self.assignment_target_name(left) if left else None
            if target_name:
                provenances = self.resolve_expr_provenances(right, env) if right else tuple()
                if not provenances:
                    env.pop(target_name, None)
                else:
                    rebased = [
                        self.rebased_provenance(base=p, new_var=target_name)
                        for p in provenances
                    ]
                    self.add_env_provenances(env, target_name, rebased)

        return self.dedupe_candidates(candidates)

    def handle_declaration(self, node, env: Env) -> list[CandidateAccess]:
        candidates: list[CandidateAccess] = []
        children = self.named_children(node)
        if not any(child.type == "init_declarator" for child in children):
            candidates.extend(self.collect_from_expression_node(node, env))
            return self.dedupe_candidates(candidates)

        for child in children:
            if child.type == "init_declarator":
                candidates.extend(self.handle_assignment_like(child, env))
        return self.dedupe_candidates(candidates)

    def analyze_statement(self, node, env: Env, return_collector: list[Provenance] | None = None) -> list[CandidateAccess]:
        candidates: list[CandidateAccess] = []

        if node.type in TRACKED_ASSIGNMENT_NODES:
            return self.handle_assignment_like(node, env)

        if node.type == "declaration":
            return self.handle_declaration(node, env)

        if node.type == "for_statement":
            loop_env = self.clone_env(env)
            for child in self.named_children(node):
                candidates.extend(self.analyze_statement(child, loop_env, return_collector))
            self.merge_env_into(env, loop_env)
            return self.dedupe_candidates(candidates)

        if node.type in {"if_statement", "while_statement", "switch_statement", "do_statement"}:
            pre_branch_env = self.clone_env(env)
            merged_children: list[Env] = []

            for child in self.named_children(node):
                child_env = self.clone_env(pre_branch_env)
                candidates.extend(self.analyze_statement(child, child_env, return_collector))
                merged_children.append(child_env)

            for child_env in merged_children:
                self.merge_env_into(env, child_env)
            return self.dedupe_candidates(candidates)

        if node.type == "compound_statement":
            scope_env = self.clone_env(env)
            candidates.extend(
                self.analyze_compound_statement(
                    node, scope_env, return_collector=return_collector
                )
            )
            self.merge_env_into(env, scope_env)
            return self.dedupe_candidates(candidates)

        if node.type in {"expression_statement", "return_statement"}:
            expr = self.first_named_child(node)
            if expr is not None:
                if expr.type in TRACKED_ASSIGNMENT_NODES:
                    candidates.extend(self.handle_assignment_like(expr, env))
                if node.type == "return_statement" and return_collector is not None:
                    return_collector.extend(self.resolve_expr_provenances(expr, env))
                candidates.extend(self.collect_from_expression_node(expr, env))
                return self.dedupe_candidates(candidates)
            return []

        if node.type == "condition_clause":
            expr = self.first_named_child(node)
            if expr is not None:
                return self.collect_from_expression_node(expr, env)
            return []

        if node.type in {"case_statement", "labeled_statement"}:
            for child in self.named_children(node):
                candidates.extend(self.analyze_statement(child, env, return_collector))
            return self.dedupe_candidates(candidates)

        for child in self.named_children(node):
            candidates.extend(self.analyze_statement(child, env, return_collector))

        return self.dedupe_candidates(candidates)

    def analyze_compound_statement(
        self,
        node,
        initial_env: Env,
        return_collector: list[Provenance] | None = None,
    ) -> list[CandidateAccess]:
        env = self.clone_env(initial_env)
        candidates: list[CandidateAccess] = []
        for child in self.named_children(node):
            candidates.extend(self.analyze_statement(child, env, return_collector))
        self.merge_env_into(initial_env, env)
        return self.dedupe_candidates(candidates)

    def extract_function_name(self, function_node) -> str:
        declarator = function_node.child_by_field_name("declarator")
        if declarator is None:
            for child in self.named_children(function_node):
                if "declarator" in child.type:
                    declarator = child
                    break
        if declarator is None:
            return "<anonymous>"
        name = self.extract_identifier_name(declarator)
        return name or "<anonymous>"

    def is_cuda_compute_function(self, function_node) -> bool:
        body = function_node.child_by_field_name("body")
        body_start = body.start_byte if body is not None else function_node.end_byte
        prefix = self.source[function_node.start_byte:body_start].decode(
            "utf-8", errors="ignore"
        )
        return "__global__" in prefix or "__device__" in prefix

    def find_function_definitions(self) -> list:
        return self.find_descendants_of_type(self.root, "function_definition")

    def collect_candidates(self) -> list[CandidateAccess]:
        candidates: list[CandidateAccess] = []
        for function_node in self.find_function_definitions():
            _function_name = self.extract_function_name(function_node)
            if not self.include_host and not self.is_cuda_compute_function(function_node):
                continue
            body = function_node.child_by_field_name("body")
            if body is None:
                for child in self.named_children(function_node):
                    if child.type == "compound_statement":
                        body = child
                        break
            if body is None:
                continue
            candidates.extend(self.analyze_compound_statement(body, {}))
        return self.dedupe_candidates(candidates)

    def build_pattern_hits(self) -> list[PatternHit]:
        candidates = self.collect_candidates()
        parsed = {candidate_key(c): parse_snippet(c.snippet) for c in candidates}

        grouped: dict[tuple[str, int, int], dict[str, list[CandidateAccess]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for cand in candidates:
            grouped[cand.scope_key][cand.reuse_key].append(cand)

        hits: list[PatternHit] = []
        suppressed: set[tuple] = set()
        high_tier_sources: dict[tuple[str, int, int], set[str]] = defaultdict(set)

        for scope_key, scope_groups in grouped.items():
            for same_source_candidates in scope_groups.values():
                unique_sites = {
                    (c.line_start, c.line_end, c.snippet) for c in same_source_candidates
                }
                if len(unique_sites) < 2:
                    continue

                ordered = sorted(unique_sites, key=lambda item: (item[0], item[1], item[2]))
                line_start = min(item[0] for item in ordered)
                line_end = max(item[1] for item in ordered)
                snippet = " ; ".join(item[2] for item in ordered)

                hits.append(
                    PatternHit(
                        pattern=4,
                        line_start=line_start,
                        line_end=line_end,
                        snippet=snippet,
                        scope_token=scope_token(scope_key),
                        mode=(
                            "in_scope"
                            if all(c.mode == "in_scope" for c in same_source_candidates)
                            else "out_of_scope"
                        ),
                    )
                )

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
                PatternHit(
                    pattern=cand.pattern,
                    line_start=cand.line_start,
                    line_end=cand.line_end,
                    snippet=cand.snippet,
                    scope_token=scope_token(cand.scope_key),
                    mode=cand.mode,
                )
            )

        unique_hits = {}
        for hit in hits:
            key = (hit.pattern, hit.line_start, hit.line_end, hit.snippet, hit.scope_token)
            unique_hits[key] = hit

        return sorted(
            unique_hits.values(),
            key=lambda h: (h.pattern, h.line_start, h.line_end, h.snippet),
        )


def format_ratio(count: int, total: int) -> str:
    if total == 0:
        return "0.00%"
    return f"{count * 100.0 / total:.2f}%"


def print_transposed_summary(counts: dict[int, int], total: int) -> None:
    headers = ["Metric", "T1", "T2", "T3", "T4", "Total"]
    rows = [
        [
            "Count",
            str(counts[1]),
            str(counts[2]),
            str(counts[3]),
            str(counts[4]),
            str(total),
        ],
        [
            "Ratio",
            format_ratio(counts[1], total),
            format_ratio(counts[2], total),
            format_ratio(counts[3], total),
            format_ratio(counts[4], total),
            "100.00%" if total else "0.00%",
        ],
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: list[str]) -> str:
        return " | ".join(f"{cell:<{widths[i]}}" for i, cell in enumerate(row))

    print(fmt(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(fmt(row))


def print_file_report(file_name: str, hits: list[PatternHit]) -> None:
    hits_by_pattern: dict[int, list[PatternHit]] = {i: [] for i in range(1, 5)}
    for hit in hits:
        hits_by_pattern[hit.pattern].append(hit)

    total = sum(len(v) for v in hits_by_pattern.values())

    print(file_name)
    print_transposed_summary(
        {pattern_id: len(hits_by_pattern[pattern_id]) for pattern_id in range(1, 5)},
        total,
    )

    detail_hits = sorted(
        hits,
        key=lambda h: (h.line_start, h.line_end, h.pattern, h.snippet),
    )
    if detail_hits:
        print("Details")
        for hit in detail_hits:
            suffix = f" || {hit.detail_suffix}" if hit.detail_suffix else ""
            print(f"[{hit.line_label}] {PATTERN_LABELS[hit.pattern]} | {hit.snippet}{suffix}")
    else:
        print("Details")
        print("(none)")
    print("")


def print_overall_report(all_hits_by_file: dict[str, list[PatternHit]]) -> None:
    overall_counts = {i: 0 for i in range(1, 5)}
    for hits in all_hits_by_file.values():
        for hit in hits:
            overall_counts[hit.pattern] += 1

    overall_total = sum(overall_counts.values())

    print("=" * 48)
    print("Overall Summary")
    print_transposed_summary(overall_counts, overall_total)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")

    try:
        parser = build_parser()
    except ParserUnavailableError as exc:
        raise SystemExit(f"Parser setup failed: {exc}")

    files = list(iter_source_files(input_dir))
    if not files:
        raise SystemExit(
            f"No source files found under {input_dir} "
            f"with extensions: {', '.join(sorted(SOURCE_EXTENSIONS))}"
        )

    all_hits_by_file: dict[str, list[PatternHit]] = {}
    analyzer_cache: dict[Path, FileAnalyzer] = {}

    for path in files:
        analyzer = FileAnalyzer(
            path,
            parser,
            input_dir,
            max_alias_depth=args.max_alias_depth,
            include_host=args.include_host,
            include_out_of_scope=args.include_out_of_scope,
            debug_memory_space=args.debug_memory_space,
            analyzer_cache=analyzer_cache,
        )
        hits = analyzer.build_pattern_hits()
        shown_name = display_file_name(input_dir, path)
        all_hits_by_file[shown_name] = hits
        print_file_report(shown_name, hits)

    print_overall_report(all_hits_by_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
