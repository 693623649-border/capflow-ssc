"""Deterministic identifier-free multi-language TAC-Graph & Type-3 MinHash engine (`CapFlow-SSC v1.3`)."""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import tree_sitter_bash
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

NODE_TYPES: tuple[str, ...] = (
    "TRIGGER_HOOK",
    "TRIGGER_TOPLEVEL",
    "TRIGGER_EXPORT",
    "ENV_READ",
    "CRED_READ",
    "DECODE_STAGE",
    "NET_EGRESS",
    "PROC_EXEC",
    "DYN_EVAL",
    "FS_WRITE",
)
NODE_TYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(NODE_TYPES)}
SINK_NODE_TYPES: frozenset[str] = frozenset(
    {
        "ENV_READ",
        "CRED_READ",
        "DECODE_STAGE",
        "NET_EGRESS",
        "PROC_EXEC",
        "DYN_EVAL",
        "FS_WRITE",
    }
)

EDGE_TYPES: tuple[str, ...] = (
    "HOOK_INVOKES_FILE",
    "CROSS_FILE_IMPORT",
    "CONTROL_FLOW_TO",
    "DATA_TAINT_TO",
    "DECODE_FEEDS_EVAL",
)
EDGE_TYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(EDGE_TYPES)}

FEATURE_NAMES: tuple[str, ...] = (
    "is_hardcoded_url",
    "is_ip_literal",
    "is_parameterized_arg",
    "is_env_tainted",
    "is_cred_tainted",
    "is_decode_tainted",
    "literal_shannon_entropy",
    "literal_len_log_bucket",
    "hex_ident_ratio",
    "is_minified_line",
    "hook_distance_inv",
    "in_install_trigger_reach",
)

LIFECYCLE_HOOKS: tuple[str, ...] = (
    "preinstall",
    "install",
    "postinstall",
    "prepare",
    "prepublish",
    "prepublishOnly",
    "preuninstall",
)

_URL_RE = re.compile(r"https?://[^\s'\"`]+", re.IGNORECASE)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HEX_RE = re.compile(r"(?:_0x[0-9a-fA-F]{2,}|\\x[0-9a-fA-F]{2}|0x[0-9a-fA-F]{4,})")
_STR_LIT_RE = re.compile(r"""'((?:[^'\\\n]|\\.)*)'|"((?:[^"\\\n]|\\.)*)"|`((?:[^`\\\n]|\\.)*)`""")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_DYN_EVAL_RE = re.compile(
    r"^(?:eval|exec|compile|function|(?:builtins|__builtins__|global|globalthis|window)\.(?:eval|exec|compile|function)|vm\.(?:runinnewcontext|runinthiscontext|script))\s*\("
)
_OBF_HEX_CALL_RE = re.compile(r"(?:^|\.)(?:a0_)?_0x[0-9a-f]{4,}\s*\(")

MAX_NODES_PER_FILE = 256
MAX_NODES_PER_PKG = 512
MAX_MOLOT_TOKENS_PER_FILE = 256
MAX_MOLOT_FILES = 32
MAX_SCAN_CHARS = 16_384

_THREAD_LOCAL = threading.local()


@lru_cache(maxsize=8)
def _minhash_params(n_hashes: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0x5EED5115)
    a = rng.integers(1, np.iinfo(np.uint64).max, size=n_hashes, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, np.iinfo(np.uint64).max, size=n_hashes, dtype=np.uint64)
    return a, b


_MINHASH_A, _MINHASH_B = _minhash_params(64)

_SHELL_NET = frozenset({"curl", "wget", "nc", "ncat", "netcat", "nslookup", "dig", "fetch", "ping"})
_SHELL_CRED = frozenset({"whoami", "id", "uname", "hostname"})
_SHELL_ENV = frozenset({"env", "printenv"})
_SHELL_DECODE = frozenset({"base64", "xxd", "gunzip", "gzip", "openssl"})
_SHELL_EVAL = frozenset({"sh", "bash", "zsh", "eval", "dash"})
_SHELL_FS = frozenset({"chmod", "rm", "mv", "cp", "tee", "mkdir", "touch"})
_CRED_SUBSTRINGS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".npmrc",
    "id_rsa",
    "/etc/passwd",
    "/etc/shadow",
    "aws_secret",
    "npm_token",
    "github_token",
    "secret_key",
    "getlogin",
    ".kube",
    ".docker",
    ".git-credentials",
    ".netrc",
    ".pypirc",
)
_KNOWN_BUILTIN_MODULES = frozenset(
    {
        "child_process",
        "fs",
        "http",
        "https",
        "net",
        "dns",
        "vm",
        "os",
        "process",
        "axios",
        "fetch",
        "subprocess",
        "urllib",
        "urllib.request",
        "requests",
        "httpx",
        "aiohttp",
        "socket",
        "http.client",
        "urllib3",
        "marshal",
        "zlib",
        "base64",
        "codecs",
        "lzma",
        "bz2",
        "binascii",
        "shutil",
        "ctypes",
        "getpass",
        "pty",
    }
)
_PY_SUBMODULES = frozenset(
    {
        "urllib.request",
        "http.client",
        "os.path",
        "ctypes.windll",
        "ctypes.cdll",
    }
)
_OPEN_WRITE_MODE_RE = re.compile(r"""['"][wax][bt+]*['"]""")


@dataclass(frozen=True)
class PackageSnapshot:
    """In-memory package snapshot mapping relative POSIX paths to UTF-8 text."""

    files: dict[str, str]
    package_name: str = ""
    cluster_id: str | None = None
    label: int | None = None
    is_hard_benign: bool = False


@dataclass
class TACNode:
    node_id: int
    node_type: str
    features: list[float]
    file_idx: int = -1


@dataclass
class TACGraph:
    """Identifier-scrubbed graph summary ready for GNN batching."""

    node_types: list[int]
    node_features: list[list[float]]
    edge_index: tuple[list[int], list[int]]
    edge_types: list[int]
    node_file_idx: list[int] = field(default_factory=list)
    raw_stats: dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=8)
def _get_language(lang_key: str) -> Language:
    if lang_key == "js":
        return Language(tree_sitter_javascript.language())
    if lang_key == "ts":
        return Language(tree_sitter_typescript.language_typescript())
    if lang_key == "py":
        return Language(tree_sitter_python.language())
    if lang_key == "bash":
        return Language(tree_sitter_bash.language())
    raise ValueError(f"Unsupported language key: {lang_key}")


def _get_parser(lang_key: str) -> Parser:
    cache: dict[str, Parser] | None = getattr(_THREAD_LOCAL, "parsers", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.parsers = cache
    parser = cache.get(lang_key)
    if parser is None:
        parser = Parser(_get_language(lang_key))
        cache[lang_key] = parser
    return parser


def _parse_with_bytes(lang_key: str, text: str) -> tuple[Any, Node, bytes]:
    parser = _get_parser(lang_key)
    raw = text.encode("utf-8", errors="replace")
    tree = parser.parse(raw)
    return tree, tree.root_node, raw


def _parse(lang_key: str, text: str) -> tuple[Parser, Node]:
    parser = _get_parser(lang_key)
    raw = text.encode("utf-8", errors="replace")
    tree = parser.parse(raw)
    return parser, tree.root_node


def _node_text(node: Node, src_bytes: bytes) -> str:
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _detect_lang(rel_path: str) -> str | None:
    low = rel_path.lower()
    if low.endswith((".js", ".mjs", ".cjs")):
        return "js"
    if low.endswith((".ts", ".tsx")):
        return "ts"
    if low.endswith(".py"):
        return "py"
    if low.endswith(".sh"):
        return "bash"
    return None


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _build_avail_norm_map(available: set[str] | None) -> dict[str, str]:
    if not available:
        return {}
    norm_map: dict[str, str] = {}
    for avail in sorted(available):
        norm_map.setdefault(posixpath.normpath(avail).lstrip("./"), avail)
    return norm_map


def _precompute_code_stats(code_blob: str) -> tuple[float, float]:
    hex_hits = len(_HEX_RE.findall(code_blob))
    hex_ratio = min(1.0, hex_hits / max(1.0, len(code_blob.split()) + 1.0))
    lines = code_blob.splitlines()
    max_line = max((len(ln) for ln in lines), default=0)
    is_mini = 1.0 if max_line >= 300 else 0.0
    return round(hex_ratio, 6), is_mini


def _extract_string_stats(
    text_blob: str,
    code_blob: str,
    *,
    rel_path: str = "",
    available_files: set[str] | None = None,
    avail_norm_map: dict[str, str] | None = None,
    precomputed_code_stats: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Compute identifier-free numeric lexical/obfuscation stats over code/literal strings."""
    scan_text = text_blob[:MAX_SCAN_CHARS]
    avail = available_files or set()
    norm_map = (
        avail_norm_map
        if avail_norm_map is not None
        else (_build_avail_norm_map(avail) if avail else None)
    )
    lit_vals: list[str] = []
    for m in _STR_LIT_RE.finditer(scan_text):
        val = m.group(1)
        if val is None:
            val = m.group(2) if m.group(2) is not None else m.group(3)
        if val is None:
            continue
        if avail and _normalize_rel_path(rel_path, val, avail, avail_norm_map=norm_map) is not None:
            continue
        lit_vals.append(val)
    longest = max(lit_vals, key=len) if lit_vals else ""
    ent = _shannon_entropy(longest)
    url_hit = 1.0 if (_URL_RE.search(scan_text) or any(_URL_RE.search(v) for v in lit_vals)) else 0.0
    ip_hit = 1.0 if (_IP_RE.search(scan_text) or any(_IP_RE.search(v) for v in lit_vals)) else 0.0
    if precomputed_code_stats is not None:
        hex_ratio, is_mini = precomputed_code_stats
    else:
        hex_ratio, is_mini = _precompute_code_stats(code_blob)
    return {
        "is_hardcoded_url": url_hit,
        "is_ip_literal": ip_hit,
        "literal_shannon_entropy": round(min(1.0, ent / 6.0), 6),
        "literal_len_log_bucket": round(min(1.0, math.log1p(len(longest)) / 10.0), 6),
        "hex_ident_ratio": hex_ratio,
        "is_minified_line": is_mini,
    }


def _make_feature_vec(
    *,
    stats: dict[str, float],
    is_param: float = 0.0,
    is_env: float = 0.0,
    is_cred: float = 0.0,
    is_decode: float = 0.0,
) -> list[float]:
    return [
        float(stats.get("is_hardcoded_url", 0.0)),
        float(stats.get("is_ip_literal", 0.0)),
        float(is_param),
        float(is_env),
        float(is_cred),
        float(is_decode),
        float(stats.get("literal_shannon_entropy", 0.0)),
        float(stats.get("literal_len_log_bucket", 0.0)),
        float(stats.get("hex_ident_ratio", 0.0)),
        float(stats.get("is_minified_line", 0.0)),
        0.0,  # hook_distance_inv populated via BFS from TRIGGER_HOOK
        0.0,  # in_install_trigger_reach populated via BFS from TRIGGER_HOOK
    ]


def _normalize_rel_path(
    base_file: str,
    ref: str,
    available: set[str],
    *,
    avail_norm_map: dict[str, str] | None = None,
) -> str | None:
    ref_clean = ref.strip().strip("'\"")
    if not ref_clean:
        return None
    base_dir = posixpath.dirname(base_file)
    cands: list[str] = []
    if ref_clean.startswith("."):
        joined = posixpath.normpath(posixpath.join(base_dir, ref_clean))
        cands.extend([joined, f"{joined}.js", f"{joined}.ts", f"{joined}.py", f"{joined}/index.js"])
    else:
        dotted = ref_clean.replace(".", "/")
        cands.extend([ref_clean, f"{ref_clean}.js", f"{ref_clean}.py", f"{dotted}.py", f"{dotted}/__init__.py"])
    norm_map = avail_norm_map if avail_norm_map is not None else _build_avail_norm_map(available)
    for c in cands:
        c_norm = posixpath.normpath(c).lstrip("./")
        hit = norm_map.get(c_norm)
        if hit is not None:
            return hit
    return None


def _file_canonical_ast_digest_with_tree(
    rel_path: str,
    content: str,
) -> tuple[str, tuple[Any, Node, bytes] | None]:
    """Path-independent digest of canonical AST structure plus reusable parse tree."""
    lang = _detect_lang(rel_path)
    if lang is None:
        return hashlib.blake2b(content.strip().encode("utf-8", errors="replace"), digest_size=16).hexdigest(), None
    tree, root, src_b = _parse_with_bytes(lang, content)
    tokens = _canonical_ast_tokens_from_root(root)
    return hashlib.blake2b("\0".join(tokens).encode("utf-8"), digest_size=16).hexdigest(), (tree, root, src_b)


def _file_canonical_ast_digest(rel_path: str, content: str) -> str:
    """Path-independent digest of canonical AST structure so renaming files preserves order."""
    digest, _ = _file_canonical_ast_digest_with_tree(rel_path, content)
    return digest


def _extract_pkg_scripts(files: dict[str, str]) -> dict[str, str]:
    for p, content in files.items():
        if posixpath.basename(p) == "package.json":
            try:
                obj = json.loads(content)
            except json.JSONDecodeError:
                return {}
            scripts = obj.get("scripts")
            if not isinstance(scripts, dict):
                return {}
            return {
                hook: str(scripts[hook])
                for hook in LIFECYCLE_HOOKS
                if isinstance(scripts.get(hook), str) and scripts[hook].strip()
            }
    return {}


@dataclass
class _GraphBuilder:
    nodes: list[TACNode] = field(default_factory=list)
    edges: list[tuple[int, int, str]] = field(default_factory=list)

    def add_node(self, node_type: str, features: list[float], file_idx: int = -1) -> int:
        nid = len(self.nodes)
        self.nodes.append(TACNode(node_id=nid, node_type=node_type, features=features, file_idx=file_idx))
        return nid

    def add_edge(self, src: int, dst: int, edge_type: str) -> None:
        self.edges.append((src, dst, edge_type))


def _parse_bash_hook(
    cmd_str: str,
    hook_nid: int,
    available_files: set[str],
    gb: _GraphBuilder,
    *,
    avail_norm_map: dict[str, str] | None = None,
) -> list[str]:
    """Parse a lifecycle bash script command via tree-sitter-bash and return invoked file paths."""
    tree, root, src_b = _parse_with_bytes("bash", cmd_str)
    _ = tree
    norm_map = avail_norm_map if avail_norm_map is not None else _build_avail_norm_map(available_files)
    base_code_stats = _precompute_code_stats(cmd_str)
    stats = _extract_string_stats(
        cmd_str,
        cmd_str,
        available_files=available_files,
        avail_norm_map=norm_map,
        precomputed_code_stats=base_code_stats,
    )

    invoked_files: list[str] = []
    cmds: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        if n.type == "command":
            cmds.append(n)
        stack.extend(reversed(n.children))
    cmds.sort(key=lambda c: c.start_byte)

    prev_nid = hook_nid
    seen_env = False
    seen_cred = False
    seen_decode = False

    for cmd in cmds[:MAX_NODES_PER_FILE]:
        words: list[str] = []
        raw_cmd = src_b[cmd.start_byte : min(cmd.end_byte, cmd.start_byte + MAX_SCAN_CHARS)].decode(
            "utf-8", errors="replace"
        )
        for ch in cmd.children:
            if ch.type in ("command_name", "word", "string", "raw_string", "concatenation"):
                words.append(_node_text(ch, src_b).strip("'\""))
        exe = posixpath.basename(words[0]) if words else ""

        if "$(" in raw_cmd or "${" in raw_cmd or re.search(r"\$[A-Z_]{2,}", raw_cmd):
            seen_env = True
            env_nid = gb.add_node("ENV_READ", _make_feature_vec(stats=stats, is_env=1.0))
            gb.add_edge(hook_nid, env_nid, "CONTROL_FLOW_TO")
        if any(tok in raw_cmd.lower() for tok in _CRED_SUBSTRINGS) or exe in _SHELL_CRED:
            seen_cred = True
            cred_nid = gb.add_node("CRED_READ", _make_feature_vec(stats=stats, is_cred=1.0))
            gb.add_edge(hook_nid, cred_nid, "CONTROL_FLOW_TO")

        if exe in ("node", "nodejs", "python", "python3", "sh", "bash"):
            for arg in words[1:]:
                if arg.startswith("-"):
                    continue
                target = _normalize_rel_path("", arg, available_files, avail_norm_map=norm_map)
                if target is not None:
                    invoked_files.append(target)

        cmd_stats = _extract_string_stats(
            raw_cmd,
            raw_cmd,
            available_files=available_files,
            avail_norm_map=norm_map,
            precomputed_code_stats=base_code_stats,
        )
        if exe in _SHELL_ENV:
            seen_env = True
            nid = gb.add_node("ENV_READ", _make_feature_vec(stats=cmd_stats, is_env=1.0))
            gb.add_edge(prev_nid, nid, "CONTROL_FLOW_TO")
            prev_nid = nid
        elif exe in _SHELL_DECODE:
            seen_decode = True
            nid = gb.add_node("DECODE_STAGE", _make_feature_vec(stats=cmd_stats, is_decode=1.0))
            gb.add_edge(prev_nid, nid, "CONTROL_FLOW_TO")
            prev_nid = nid
        elif exe in _SHELL_NET:
            nid = gb.add_node(
                "NET_EGRESS",
                _make_feature_vec(
                    stats=cmd_stats,
                    is_env=1.0 if seen_env else 0.0,
                    is_cred=1.0 if seen_cred else 0.0,
                ),
            )
            gb.add_edge(prev_nid, nid, "DATA_TAINT_TO" if (seen_env or seen_cred) else "CONTROL_FLOW_TO")
            prev_nid = nid
        elif exe in _SHELL_EVAL or (
            exe in ("node", "nodejs") and any(w in ("-e", "--eval") for w in words[1:])
        ) or (exe in ("python", "python3") and "-c" in words[1:]):
            nid = gb.add_node(
                "DYN_EVAL",
                _make_feature_vec(stats=cmd_stats, is_decode=1.0 if seen_decode else 0.0),
            )
            gb.add_edge(prev_nid, nid, "DECODE_FEEDS_EVAL" if seen_decode else "CONTROL_FLOW_TO")
            prev_nid = nid
        elif exe in _SHELL_FS:
            nid = gb.add_node("FS_WRITE", _make_feature_vec(stats=cmd_stats))
            gb.add_edge(prev_nid, nid, "CONTROL_FLOW_TO")
            prev_nid = nid
        elif exe not in ("", "echo", "exit", "true", "false") and exe not in (
            "node",
            "nodejs",
            "python",
            "python3",
        ):
            nid = gb.add_node("PROC_EXEC", _make_feature_vec(stats=cmd_stats, is_env=1.0 if seen_env else 0.0))
            gb.add_edge(prev_nid, nid, "CONTROL_FLOW_TO")
            prev_nid = nid

    return invoked_files


def _canon_mod_name(raw_mod: str) -> str:
    s = raw_mod.strip().strip("'\"").removeprefix("node:")
    if s in ("fs/promises", "fs.promises"):
        return "fs"
    if s in ("node-fetch", "cross-fetch", "isomorphic-fetch"):
        return "fetch"
    return s


def _strip_string_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] in ("'", '"', "`") and s[-1] == s[0]:
        return s[1:-1]
    return s


def _extract_require_mod(node: Node, src_b: bytes) -> str | None:
    if node.type != "call_expression":
        return None
    fn = node.child_by_field_name("function")
    if fn is None:
        return None
    fn_txt = _node_text(fn, src_b).strip()
    if fn_txt != "require" and not fn_txt.endswith(".require"):
        return None
    args = node.child_by_field_name("arguments")
    if args is None:
        return None
    for ch in args.children:
        if ch.type == "string":
            return _canon_mod_name(_strip_string_quotes(_node_text(ch, src_b)))
    return None


def _bind_js_object_pattern(
    pattern_node: Node,
    prefix: str,
    src_b: bytes,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> None:
    for ch in pattern_node.children:
        if ch.type == "shorthand_property_identifier_pattern":
            prop = _node_text(ch, src_b).strip()
            if prop:
                sym_aliases[prop] = f"{prefix}.{prop}"
        elif ch.type == "pair_pattern":
            k_node = ch.child_by_field_name("key")
            v_node = ch.child_by_field_name("value")
            if k_node is None or v_node is None:
                continue
            key = _node_text(k_node, src_b).strip()
            if not key:
                continue
            target = f"{prefix}.{key}"
            if v_node.type == "identifier":
                local = _node_text(v_node, src_b).strip()
                if local:
                    sym_aliases[local] = target
                    if target in ("fs.promises",):
                        mod_aliases[local] = "fs"
            elif v_node.type == "object_pattern":
                _bind_js_object_pattern(v_node, target, src_b, mod_aliases, sym_aliases)


def _resolve_expr_target(
    expr_node: Node,
    src_b: bytes,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> tuple[str | None, bool]:
    """Return `(canonical_target, is_module_level)` for JS/TS assignment RHS expressions."""
    if expr_node.type == "await_expression":
        for ch in expr_node.children:
            if ch.type != "await":
                return _resolve_expr_target(ch, src_b, mod_aliases, sym_aliases)
    if expr_node.type == "call_expression":
        req_mod = _extract_require_mod(expr_node, src_b)
        if req_mod:
            return req_mod, True
        return None, False
    if expr_node.type == "identifier":
        ident = _node_text(expr_node, src_b).strip()
        if ident in mod_aliases:
            return mod_aliases[ident], True
        if ident in sym_aliases:
            return sym_aliases[ident], False
        if ident in _KNOWN_BUILTIN_MODULES:
            return ident, True
        return None, False
    if expr_node.type in ("member_expression", "attribute"):
        obj = expr_node.child_by_field_name("object")
        prop = expr_node.child_by_field_name("property") or expr_node.child_by_field_name("attribute")
        if obj is not None and prop is not None:
            base, _ = _resolve_expr_target(obj, src_b, mod_aliases, sym_aliases)
            if base:
                return f"{base}.{_node_text(prop, src_b).strip()}", False
    return None, False


def _update_aliases_from_node(
    ast_n: Node,
    src_b: bytes,
    lang: str,
    mod_aliases: dict[str, str],
    sym_aliases: dict[str, str],
) -> None:
    """Update per-file module and symbol alias maps from import or assignment AST nodes."""
    nt = ast_n.type
    if lang in ("js", "ts"):
        if nt == "import_statement":
            mod_str: str | None = None
            from_idx = len(ast_n.children)
            for i, ch in enumerate(ast_n.children):
                if ch.type == "string":
                    mod_str = _canon_mod_name(_strip_string_quotes(_node_text(ch, src_b)))
                elif ch.type == "from":
                    from_idx = i
            if not mod_str:
                return
            stack: list[Node] = list(reversed(ast_n.children[:from_idx]))
            while stack:
                n = stack.pop()
                if n.type == "namespace_import":
                    for ch in n.children:
                        if ch.type == "identifier":
                            mod_aliases[_node_text(ch, src_b).strip()] = mod_str
                elif n.type == "import_specifier":
                    name_n = n.child_by_field_name("name")
                    alias_n = n.child_by_field_name("alias")
                    if name_n is None:
                        ids = [c for c in n.children if c.type == "identifier"]
                        if ids:
                            name_n = ids[0]
                            alias_n = ids[1] if len(ids) > 1 else None
                    if name_n is not None:
                        orig = _node_text(name_n, src_b).strip()
                        local = _node_text(alias_n or name_n, src_b).strip()
                        if local and orig:
                            sym_aliases[local] = f"{mod_str}.{orig}"
                elif n.type == "identifier":
                    ident = _node_text(n, src_b).strip()
                    if ident:
                        mod_aliases[ident] = mod_str
                elif n.type in ("import_clause", "named_imports"):
                    stack.extend(reversed(n.children))
            return

        if nt in ("variable_declarator", "assignment_expression"):
            lhs = ast_n.child_by_field_name("name") or ast_n.child_by_field_name("left")
            rhs = ast_n.child_by_field_name("value") or ast_n.child_by_field_name("right")
            if lhs is None or rhs is None:
                return
            target, is_mod = _resolve_expr_target(rhs, src_b, mod_aliases, sym_aliases)
            if not target:
                return
            if lhs.type == "identifier":
                local = _node_text(lhs, src_b).strip()
                if local:
                    if is_mod:
                        mod_aliases[local] = target
                    else:
                        sym_aliases[local] = target
            elif lhs.type == "object_pattern":
                _bind_js_object_pattern(lhs, target, src_b, mod_aliases, sym_aliases)
        return

    if lang == "py":
        if nt == "import_statement":
            for ch in ast_n.children:
                if ch.type == "dotted_name":
                    mod = _node_text(ch, src_b).strip()
                    if mod:
                        mod_aliases[mod] = mod
                elif ch.type == "aliased_import":
                    name_n = ch.child_by_field_name("name")
                    alias_n = ch.child_by_field_name("alias")
                    if name_n is not None and alias_n is not None:
                        mod_aliases[_node_text(alias_n, src_b).strip()] = _node_text(name_n, src_b).strip()
            return
        if nt == "import_from_statement":
            seen_import_kw = False
            mod_name = ""
            for ch in ast_n.children:
                if ch.type == "import":
                    seen_import_kw = True
                    continue
                if not seen_import_kw:
                    if ch.type in ("dotted_name", "relative_import"):
                        mod_name = _node_text(ch, src_b).strip()
                else:
                    if not mod_name:
                        continue
                    if ch.type == "dotted_name":
                        sym = _node_text(ch, src_b).strip()
                        if sym:
                            full = f"{mod_name}.{sym}"
                            sym_aliases[sym] = full
                            if full in _PY_SUBMODULES or sym in ("request", "client", "environ"):
                                mod_aliases[sym] = full
                    elif ch.type == "aliased_import":
                        name_n = ch.child_by_field_name("name")
                        alias_n = ch.child_by_field_name("alias")
                        if name_n is not None and alias_n is not None:
                            sym = _node_text(name_n, src_b).strip()
                            alias = _node_text(alias_n, src_b).strip()
                            full = f"{mod_name}.{sym}"
                            sym_aliases[alias] = full
                            if full in _PY_SUBMODULES or sym in ("request", "client", "environ"):
                                mod_aliases[alias] = full
            return
        if nt == "assignment":
            lhs = ast_n.child_by_field_name("left")
            rhs = ast_n.child_by_field_name("right")
            if lhs is None or rhs is None or lhs.type != "identifier":
                return
            local = _node_text(lhs, src_b).strip()
            if not local:
                return
            if rhs.type == "call":
                callee = _extract_callee_text(rhs, src_b)
                resolved = _resolve_callee(callee, mod_aliases, sym_aliases).lower()
                if resolved in ("socket", "socket.socket"):
                    mod_aliases[local] = "socket"
                elif resolved in ("requests.session", "session") or resolved.startswith(("httpx.client", "aiohttp.clientsession")):
                    mod_aliases[local] = "requests"
                elif resolved in ("http.client.httpconnection", "http.client.httpsconnection", "httpconnection", "httpsconnection"):
                    mod_aliases[local] = "http.client"
            elif rhs.type in ("identifier", "attribute"):
                target, is_mod = _resolve_expr_target(rhs, src_b, mod_aliases, sym_aliases)
                if target:
                    if is_mod:
                        mod_aliases[local] = target
                    else:
                        sym_aliases[local] = target


def _extract_import_aliases(root: Node, src_b: bytes, lang: str) -> tuple[dict[str, str], dict[str, str]]:
    """Pre-pass collecting static ES6 / Python import aliases for hoisted identifier resolution."""
    mod_aliases: dict[str, str] = {}
    sym_aliases: dict[str, str] = {}
    if lang not in ("js", "ts", "py"):
        return mod_aliases, sym_aliases
    import_nodes: list[Node] = []
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        if n.type in ("import_statement", "import_from_statement"):
            import_nodes.append(n)
        stack.extend(reversed(n.children))
    import_nodes.sort(key=lambda x: x.start_byte)
    for n in import_nodes:
        _update_aliases_from_node(n, src_b, lang, mod_aliases, sym_aliases)
    return mod_aliases, sym_aliases


def _resolve_callee(callee: str, mod_aliases: dict[str, str], sym_aliases: dict[str, str]) -> str:
    """Resolve destructured or module-aliased callee names to canonical module.symbol strings."""
    c = callee.strip()
    if not c:
        return c
    if c.startswith("require("):
        m = re.match(r"^require\(\s*['\"]([^'\"]+)['\"]\s*\)\.(.*)$", c)
        if m:
            return f"{_canon_mod_name(m.group(1))}.{m.group(2)}"
    if "." not in c:
        return sym_aliases.get(c) or mod_aliases.get(c) or c
    head, rest = c.split(".", 1)
    if head in mod_aliases:
        return f"{mod_aliases[head]}.{rest}"
    if head in sym_aliases:
        return f"{sym_aliases[head]}.{rest}"
    return c


def _extract_callee_text(call_node: Node, src_b: bytes) -> str:
    """Return bounded callee expression for a call AST node, excluding argument lists and IIFEs."""
    fn = call_node.child_by_field_name("function")
    if fn is None or fn.type in ("function_expression", "arrow_function", "parenthesized_expression"):
        return ""
    if fn.type in ("member_expression", "attribute"):
        obj = fn.child_by_field_name("object")
        if obj is not None and obj.type in ("call_expression", "call"):
            if (obj.end_byte - obj.start_byte) <= 128 and _node_text(obj, src_b).lstrip().startswith("require"):
                return _node_text(fn, src_b)[:256]
            prop = fn.child_by_field_name("property") or fn.child_by_field_name("attribute")
            if prop is not None and (prop.end_byte - prop.start_byte) <= 128:
                return "." + _node_text(prop, src_b)
            return ""
    if (fn.end_byte - fn.start_byte) <= 256:
        return _node_text(fn, src_b)
    prop = fn.child_by_field_name("property") or fn.child_by_field_name("attribute")
    if prop is not None and (prop.end_byte - prop.start_byte) <= 128:
        return "." + _node_text(prop, src_b)
    return ""


def _classify_code_call(call_text: str, full_call_text: str = "") -> str | None:
    low = call_text.lower()
    if any(
        k in low
        for k in (
            "buffer.from",
            "atob",
            "b64decode",
            "fromhex",
            "zlib.decompress",
            "decode(",
            "marshal.loads",
            "codecs.decode",
            "lzma.decompress",
            "bz2.decompress",
            "fernet",
            "unhexlify",
            "tohex(",
        )
    ) or _OBF_HEX_CALL_RE.search(low):
        return "DECODE_STAGE"
    if any(
        k in low
        for k in (
            "https.request",
            "http.request",
            "https.get",
            "http.get",
            "https.post",
            "http.post",
            "fetch(",
            "axios",
            "urllib.request.urlopen",
            "urllib.request.urlretrieve",
            "urlopen(",
            "urlretrieve(",
            "requests.post",
            "requests.get",
            "requests.put",
            "requests.head",
            "requests.request",
            "socket.connect",
            "socket.create_connection",
            "socket.send(",
            "socket.sendall(",
            "socket.sendto(",
            "net.connect",
            "net.createconnection",
            "dns.resolve",
            "dns.lookup",
            "http.client",
            "urllib3",
            "httpx.",
            "aiohttp",
            "xmlhttprequest",
            "websocket",
            "require('https').get",
            'require("https").get',
            "require('http').get",
            'require("http").get',
            "require('https').request",
            'require("https").request',
            "require('http').request",
            'require("http").request',
        )
    ):
        return "NET_EGRESS"
    if any(
        k in low
        for k in (
            "child_process.",
            "child_process(",
            "child_process",
            "execsync",
            "spawnsync",
            ".spawn(",
            "execfile",
            "os.system",
            "os.popen",
            "os.exec",
            "os.spawn",
            "pty.spawn",
            "subprocess.",
            "ctypes.windll",
            "ctypes.cdll",
            "pip.main",
            "child_process.exec(",
            "cp.exec(",
            "proc.exec(",
        )
    ):
        return "PROC_EXEC"
    full_low = full_call_text.lower()
    if any(
        k in low
        for k in (
            "os.userinfo",
            "os.hostname",
            "os.homedir",
            "os.path.expanduser",
            "os.getlogin",
            "getpass.getuser",
            "socket.gethostname",
        )
    ) or (
        full_low
        and any(k in low for k in ("fs.readfile", "readfilesync(", "readfile(", "open(", "read_text(", "read_bytes("))
        and any(sub in full_low for sub in _CRED_SUBSTRINGS)
    ):
        return "CRED_READ"
    if any(k in low for k in ("os.getenv(", "os.environ.get(")):
        return "ENV_READ"
    if _DYN_EVAL_RE.search(low):
        return "DYN_EVAL"
    if any(
        k in low
        for k in (
            "writefile",
            "appendfile",
            "createwritestream",
            "fs.open(",
            "write_text",
            "write_bytes",
            "createshortcut",
            "os.makedirs",
            "shutil.copy",
            "shutil.move",
        )
    ) or (
        low.startswith("open(") and bool(_OPEN_WRITE_MODE_RE.search(full_low))
    ):
        return "FS_WRITE"
    return None


def _analyze_code_file(
    rel_path: str,
    content: str,
    lang: str,
    available_files: set[str],
    gb: _GraphBuilder,
    entry_is_export: bool,
    *,
    file_idx: int = 0,
    entry_node_type: str | None = None,
    avail_norm_map: dict[str, str] | None = None,
    parsed: tuple[Any, Node, bytes] | None = None,
) -> tuple[int, list[str]]:
    """Parse one JS/TS/Py file into TAC-Graph nodes/edges with identifier-free features."""
    if parsed is None:
        tree, root, src_b = _parse_with_bytes(lang, content)
    else:
        tree, root, src_b = parsed
    _ = tree
    norm_map = avail_norm_map if avail_norm_map is not None else _build_avail_norm_map(available_files)
    precomp = _precompute_code_stats(content)
    file_stats = _extract_string_stats(
        content,
        content,
        rel_path=rel_path,
        available_files=available_files,
        avail_norm_map=norm_map,
        precomputed_code_stats=precomp,
    )
    trig_type = entry_node_type if entry_node_type is not None else ("TRIGGER_EXPORT" if entry_is_export else "TRIGGER_TOPLEVEL")
    trig_nid = gb.add_node(trig_type, _make_feature_vec(stats=file_stats), file_idx=file_idx)

    mod_aliases, sym_aliases = _extract_import_aliases(root, src_b, lang)
    imports: list[str] = []
    events: list[tuple[int, str, Node]] = []
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        nt = n.type
        if lang in ("js", "ts"):
            if nt == "import_statement":
                txt = src_b[n.start_byte : min(n.end_byte, n.start_byte + MAX_SCAN_CHARS)].decode(
                    "utf-8", errors="replace"
                )
                m = re.search(r"from\s+['\"]([^'\"]+)['\"]", txt)
                if m:
                    resolved = _normalize_rel_path(rel_path, m.group(1), available_files, avail_norm_map=norm_map)
                    if resolved and resolved != rel_path:
                        imports.append(resolved)
            elif nt == "call_expression":
                callee = _extract_callee_text(n, src_b)
                if callee == "require" or callee.endswith(".require"):
                    txt = src_b[n.start_byte : min(n.end_byte, n.start_byte + MAX_SCAN_CHARS)].decode(
                        "utf-8", errors="replace"
                    )
                    m = re.match(r"require\s*\(\s*['\"]([^'\"]+)['\"]\s*\)", txt)
                    if m:
                        resolved = _normalize_rel_path(rel_path, m.group(1), available_files, avail_norm_map=norm_map)
                        if resolved and resolved != rel_path:
                            imports.append(resolved)
        elif lang == "py":
            if nt == "import_from_statement":
                txt = src_b[n.start_byte : min(n.end_byte, n.start_byte + MAX_SCAN_CHARS)].decode(
                    "utf-8", errors="replace"
                )
                m = re.match(r"from\s+([.\w]+)\s+import", txt)
                if m:
                    resolved = _normalize_rel_path(rel_path, m.group(1), available_files, avail_norm_map=norm_map)
                    if resolved and resolved != rel_path:
                        imports.append(resolved)
            elif nt == "import_statement":
                txt = src_b[n.start_byte : min(n.end_byte, n.start_byte + MAX_SCAN_CHARS)].decode(
                    "utf-8", errors="replace"
                )
                m = re.match(r"import\s+([.\w]+)", txt)
                if m:
                    resolved = _normalize_rel_path(rel_path, m.group(1), available_files, avail_norm_map=norm_map)
                    if resolved and resolved != rel_path:
                        imports.append(resolved)

        if nt in ("variable_declarator", "assignment", "assignment_expression"):
            events.append((n.start_byte, "assign", n))
        elif nt in ("call_expression", "call"):
            events.append((n.start_byte, "call", n))
        stack.extend(reversed(n.children))

    events.sort(key=lambda x: x[0])

    # Track intraprocedural variable taints by source line / assignment AST node
    tainted_vars: dict[str, tuple[set[str], int]] = {}
    env_taint_rhs_spans: list[tuple[int, int]] = []

    def _expr_taint(expr_text: str) -> tuple[set[str], list[int]]:
        capped = expr_text[:MAX_SCAN_CHARS]
        kinds: set[str] = set()
        srcs: list[int] = []
        low = capped.lower()
        if "process.env" in low or "os.environ" in low or "os.getenv" in low:
            kinds.add("env")
        if any(sub in low for sub in _CRED_SUBSTRINGS) or any(
            k in low for k in ("aws_secret", "ssh", "npm_token")
        ):
            kinds.add("cred")
        if any(k in low for k in ("buffer.from", "atob(", "b64decode", "fromhex", "decompress", "marshal.loads")):
            kinds.add("decode")
        if tainted_vars or mod_aliases or sym_aliases:
            idents = set(_IDENT_RE.findall(capped))
            for id_tok in idents:
                if id_tok in tainted_vars:
                    v_kinds, v_nid = tainted_vars[id_tok]
                    kinds.update(v_kinds)
                    srcs.append(v_nid)
                target = sym_aliases.get(id_tok) or mod_aliases.get(id_tok)
                if target:
                    t_low = target.lower()
                    if t_low in ("process.env", "os.environ", "os.getenv"):
                        kinds.add("env")
                    elif t_low in ("base64.b64decode", "zlib.decompress", "marshal.loads", "codecs.decode", "binascii.unhexlify"):
                        kinds.add("decode")
                    elif t_low in ("os.getlogin", "getpass.getuser", "os.homedir", "os.userinfo", "socket.gethostname"):
                        kinds.add("cred")
        return kinds, srcs

    seen_spans: set[tuple[int, int, str]] = set()
    cap_nodes = 0
    for _, ev_kind, ast_n in events:
        if cap_nodes >= MAX_NODES_PER_FILE:
            break
        if ev_kind == "assign":
            _update_aliases_from_node(ast_n, src_b, lang, mod_aliases, sym_aliases)
            txt = src_b[ast_n.start_byte : min(ast_n.end_byte, ast_n.start_byte + MAX_SCAN_CHARS)].decode(
                "utf-8", errors="replace"
            )
            lhs_rhs = txt.split("=", 1)
            if len(lhs_rhs) != 2:
                continue
            lhs_var = re.sub(r"\b(?:const|let|var)\b", "", lhs_rhs[0]).strip()
            rhs = lhs_rhs[1].strip()
            if not re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", lhs_var):
                continue
            kinds, _ = _expr_taint(rhs)
            if not kinds:
                continue
            rhs_stats = _extract_string_stats(
                rhs,
                txt,
                rel_path=rel_path,
                available_files=available_files,
                avail_norm_map=norm_map,
                precomputed_code_stats=precomp,
            )
            feat = _make_feature_vec(
                stats=rhs_stats,
                is_env=1.0 if "env" in kinds else 0.0,
                is_cred=1.0 if "cred" in kinds else 0.0,
                is_decode=1.0 if "decode" in kinds else 0.0,
            )
            if "decode" in kinds:
                nid = gb.add_node("DECODE_STAGE", feat, file_idx=file_idx)
            elif "cred" in kinds:
                nid = gb.add_node("CRED_READ", feat, file_idx=file_idx)
            else:
                nid = gb.add_node("ENV_READ", feat, file_idx=file_idx)
            if "env" in kinds:
                env_taint_rhs_spans.append((ast_n.start_byte, ast_n.end_byte))
            gb.add_edge(trig_nid, nid, "CONTROL_FLOW_TO")
            tainted_vars[lhs_var] = (kinds, nid)
            cap_nodes += 1
        else:
            callee = _extract_callee_text(ast_n, src_b)
            resolved_callee = _resolve_callee(callee, mod_aliases, sym_aliases) if callee else ""
            txt = src_b[ast_n.start_byte : min(ast_n.end_byte, ast_n.start_byte + MAX_SCAN_CHARS)].decode(
                "utf-8", errors="replace"
            )
            sink_type = _classify_code_call(resolved_callee + "(", txt) if resolved_callee else None
            if sink_type is None:
                continue
            if sink_type == "ENV_READ" and any(
                s <= ast_n.start_byte and ast_n.end_byte <= e for s, e in env_taint_rhs_spans
            ):
                continue
            span_key = (ast_n.start_byte, ast_n.end_byte, sink_type)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)
            kinds, taint_nids = _expr_taint(txt)
            c_stats = _extract_string_stats(
                txt,
                content,
                rel_path=rel_path,
                available_files=available_files,
                avail_norm_map=norm_map,
                precomputed_code_stats=precomp,
            )
            is_param = 1.0 if ("(" in txt and c_stats["is_hardcoded_url"] == 0.0 and not taint_nids) else 0.0
            sink_nid = gb.add_node(
                sink_type,
                _make_feature_vec(
                    stats=c_stats,
                    is_param=is_param,
                    is_env=1.0 if "env" in kinds else 0.0,
                    is_cred=1.0 if "cred" in kinds else 0.0,
                    is_decode=1.0 if "decode" in kinds else 0.0,
                ),
                file_idx=file_idx,
            )
            if "env" in kinds and not taint_nids:
                env_nid = gb.add_node("ENV_READ", _make_feature_vec(stats=c_stats, is_env=1.0), file_idx=file_idx)
                gb.add_edge(trig_nid, env_nid, "CONTROL_FLOW_TO")
                taint_nids.append(env_nid)
            if "cred" in kinds and not any(gb.nodes[t].node_type == "CRED_READ" for t in taint_nids):
                cred_nid = gb.add_node("CRED_READ", _make_feature_vec(stats=c_stats, is_cred=1.0), file_idx=file_idx)
                gb.add_edge(trig_nid, cred_nid, "CONTROL_FLOW_TO")
                taint_nids.append(cred_nid)
            if "decode" in kinds and sink_type == "DYN_EVAL":
                dec_nids = [t for t in taint_nids if gb.nodes[t].node_type == "DECODE_STAGE"]
                if not dec_nids:
                    dec_nid = gb.add_node("DECODE_STAGE", _make_feature_vec(stats=c_stats, is_decode=1.0), file_idx=file_idx)
                    gb.add_edge(trig_nid, dec_nid, "CONTROL_FLOW_TO")
                    dec_nids.append(dec_nid)
                for dn in dec_nids:
                    gb.add_edge(dn, sink_nid, "DECODE_FEEDS_EVAL")
            gb.add_edge(trig_nid, sink_nid, "CONTROL_FLOW_TO")
            for tn in taint_nids:
                if tn != sink_nid:
                    etype = "DECODE_FEEDS_EVAL" if (gb.nodes[tn].node_type == "DECODE_STAGE" and sink_type == "DYN_EVAL") else "DATA_TAINT_TO"
                    gb.add_edge(tn, sink_nid, etype)
            cap_nodes += 1

    return trig_nid, list(dict.fromkeys(imports))


def _prune_and_cap_graph(gb: _GraphBuilder, max_nodes: int = MAX_NODES_PER_PKG) -> int:
    """Prune isolated `TRIGGER_EXPORT` nodes and cap giant graphs deterministically by priority."""
    n_before = len(gb.nodes)
    if n_before == 0:
        return 0

    in_deg = [0] * n_before
    out_deg = [0] * n_before
    for s, d, _ in gb.edges:
        if 0 <= s < n_before and 0 <= d < n_before:
            out_deg[s] += 1
            in_deg[d] += 1

    keep_mask = [
        not (n.node_type == "TRIGGER_EXPORT" and in_deg[i] == 0 and out_deg[i] == 0)
        for i, n in enumerate(gb.nodes)
    ]
    if not any(keep_mask):
        keep_mask[0] = True

    cand_idxs = [i for i, keep in enumerate(keep_mask) if keep]
    if len(cand_idxs) > max_nodes:

        def _priority_key(idx: int) -> tuple[int, int]:
            node = gb.nodes[idx]
            nt = node.node_type
            if nt == "TRIGGER_HOOK":
                tier = 0
            elif nt in SINK_NODE_TYPES and float(node.features[11]) >= 0.5:
                tier = 1
            elif nt in SINK_NODE_TYPES:
                tier = 2
            elif nt == "TRIGGER_TOPLEVEL":
                tier = 3
            else:
                tier = 4
            return (tier, idx)

        selected = sorted(sorted(cand_idxs, key=_priority_key)[:max_nodes])
    else:
        selected = cand_idxs

    if len(selected) == n_before:
        return n_before

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(selected)}
    gb.nodes = [
        TACNode(
            node_id=new_i,
            node_type=gb.nodes[old_i].node_type,
            features=gb.nodes[old_i].features,
            file_idx=gb.nodes[old_i].file_idx,
        )
        for new_i, old_i in enumerate(selected)
    ]
    gb.edges = [
        (old_to_new[s], old_to_new[d], et)
        for s, d, et in gb.edges
        if s in old_to_new and d in old_to_new
    ]
    return n_before


def _extract_hook_target_paths(pkg: PackageSnapshot) -> set[str]:
    """Identify files directly named in package.json lifecycle scripts without mutating graph."""
    scripts = _extract_pkg_scripts(pkg.files)
    if not scripts:
        return set()
    available = set(pkg.files.keys())
    norm_map = _build_avail_norm_map(available)
    targets: set[str] = set()
    for hook_name in LIFECYCLE_HOOKS:
        cmd_str = scripts.get(hook_name)
        if not cmd_str:
            continue
        _, root, src_b = _parse_with_bytes("bash", cmd_str)
        stack: list[Node] = [root]
        while stack:
            n = stack.pop()
            if n.type == "command":
                words = [
                    _node_text(ch, src_b).strip("'\"")
                    for ch in n.children
                    if ch.type in ("command_name", "word", "string", "raw_string", "concatenation")
                ]
                exe = posixpath.basename(words[0]) if words else ""
                if exe in ("node", "nodejs", "python", "python3", "sh", "bash"):
                    for arg in words[1:]:
                        if arg.startswith("-"):
                            continue
                        hit = _normalize_rel_path("", arg, available, avail_norm_map=norm_map)
                        if hit is not None:
                            targets.add(hit)
            stack.extend(reversed(n.children))
    return targets


def build_tac_graph_with_file_map(pkg: PackageSnapshot) -> tuple[TACGraph, dict[str, int]]:
    """Build deterministic, identifier-free cross-file TAC-Graph plus `{rel_path: structural_file_idx}`."""
    gb = _GraphBuilder()
    available_files = set(pkg.files.keys())
    avail_norm_map = _build_avail_norm_map(available_files)
    scripts = _extract_pkg_scripts(pkg.files)

    hook_nids: list[int] = []
    hook_invocations: list[tuple[int, str]] = []
    for hook_name in LIFECYCLE_HOOKS:
        if hook_name not in scripts:
            continue
        cmd_str = scripts[hook_name]
        stats = _extract_string_stats(
            cmd_str,
            cmd_str,
            available_files=available_files,
            avail_norm_map=avail_norm_map,
        )
        h_nid = gb.add_node("TRIGGER_HOOK", _make_feature_vec(stats=stats), file_idx=-1)
        hook_nids.append(h_nid)
        for target in _parse_bash_hook(
            cmd_str,
            h_nid,
            available_files,
            gb,
            avail_norm_map=avail_norm_map,
        ):
            hook_invocations.append((h_nid, target))

    # Order code files structurally (hook-invoked first, then setup/init/index, sorted by AST digest — NEVER filename!)
    code_paths = [p for p in pkg.files if _detect_lang(p) is not None]
    digests: dict[str, str] = {}
    parsed_cache: dict[str, tuple[Any, Node, bytes] | None] = {}
    for p in code_paths:
        dig, p_obj = _file_canonical_ast_digest_with_tree(p, pkg.files[p])
        digests[p] = dig
        parsed_cache[p] = p_obj

    hook_target_set = {t for _, t in hook_invocations}
    entry_names = {"setup.py", "__init__.py", "index.js", "index.ts"}
    code_paths.sort(
        key=lambda p: (
            0 if p in hook_target_set else (1 if posixpath.basename(p).lower() in entry_names else 2),
            digests[p],
        )
    )

    file_trig: dict[str, int] = {}
    file_imports: dict[str, list[str]] = {}
    file_to_tac_idx: dict[str, int] = {}
    for f_idx, p in enumerate(code_paths):
        lang = _detect_lang(p)
        assert lang is not None
        base_low = posixpath.basename(p).lower()
        is_py_setup_hook = lang == "py" and base_low == "setup.py" and bool(pkg.files[p].strip())
        file_to_tac_idx[p] = f_idx
        trig_nid, imps = _analyze_code_file(
            p,
            pkg.files[p],
            lang,
            available_files,
            gb,
            entry_is_export=(p not in hook_target_set and base_low not in entry_names),
            file_idx=f_idx,
            entry_node_type="TRIGGER_HOOK" if is_py_setup_hook else None,
            avail_norm_map=avail_norm_map,
            parsed=parsed_cache[p],
        )
        if is_py_setup_hook:
            hook_nids.append(trig_nid)
        file_trig[p] = trig_nid
        file_imports[p] = imps

    for h_nid, target in hook_invocations:
        if target in file_trig:
            gb.add_edge(h_nid, file_trig[target], "HOOK_INVOKES_FILE")

    for p, imps in file_imports.items():
        src_t = file_trig[p]
        for target in imps:
            if target in file_trig:
                gb.add_edge(src_t, file_trig[target], "CROSS_FILE_IMPORT")

    # Populate hook_distance_inv & in_install_trigger_reach via deterministic BFS from TRIGGER_HOOK
    adj: dict[int, list[int]] = {n.node_id: [] for n in gb.nodes}
    for s, d, _ in gb.edges:
        adj[s].append(d)

    dist: dict[int, int] = {}
    q: deque[int] = deque()
    for hn in hook_nids:
        dist[hn] = 0
        q.append(hn)
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)

    for node in gb.nodes:
        if node.node_id in dist:
            node.features[10] = round(1.0 / (1.0 + dist[node.node_id]), 6)
            node.features[11] = 1.0

    n_nodes_before_cap = _prune_and_cap_graph(gb, max_nodes=MAX_NODES_PER_PKG)

    src_idx = [s for s, _, _ in gb.edges]
    dst_idx = [d for _, d, _ in gb.edges]
    e_types = [EDGE_TYPE_TO_ID[et] for _, _, et in gb.edges]
    graph = TACGraph(
        node_types=[NODE_TYPE_TO_ID[n.node_type] for n in gb.nodes],
        node_features=[n.features for n in gb.nodes],
        edge_index=(src_idx, dst_idx),
        edge_types=e_types,
        node_file_idx=[n.file_idx for n in gb.nodes],
        raw_stats={
            "n_nodes": len(gb.nodes),
            "n_nodes_before_cap": n_nodes_before_cap,
            "n_edges": len(gb.edges),
            "n_hooks": sum(1 for n in gb.nodes if n.node_type == "TRIGGER_HOOK"),
            "n_cross_file_edges": sum(1 for _, _, et in gb.edges if et in ("HOOK_INVOKES_FILE", "CROSS_FILE_IMPORT")),
            "n_code_files": len(code_paths),
        },
    )
    return graph, file_to_tac_idx


def build_tac_graph(pkg: PackageSnapshot) -> TACGraph:
    """Build deterministic, identifier-free cross-file + Bash/setup.py install-hook TAC-Graph."""
    graph, _ = build_tac_graph_with_file_map(pkg)
    return graph


def _extract_file_call_events(
    root: Node,
    src_b: bytes,
    lang: str,
) -> list[tuple[str | None, str]]:
    """Extract ordered `(sink_kind_or_none, bounded_call_text)` resolving per-file import aliases."""
    mod_aliases, sym_aliases = _extract_import_aliases(root, src_b, lang)
    events: list[tuple[int, str, Node]] = []
    stack: list[Node] = [root]
    while stack:
        n = stack.pop()
        nt = n.type
        if nt in ("variable_declarator", "assignment", "assignment_expression"):
            events.append((n.start_byte, "assign", n))
        elif nt in ("call_expression", "call"):
            events.append((n.start_byte, "call", n))
        stack.extend(reversed(n.children))
    events.sort(key=lambda x: x[0])

    out: list[tuple[str | None, str]] = []
    for _, ev_kind, ast_n in events:
        if ev_kind == "assign":
            _update_aliases_from_node(ast_n, src_b, lang, mod_aliases, sym_aliases)
        else:
            callee = _extract_callee_text(ast_n, src_b)
            resolved = _resolve_callee(callee, mod_aliases, sym_aliases) if callee else ""
            txt = src_b[ast_n.start_byte : min(ast_n.end_byte, ast_n.start_byte + MAX_SCAN_CHARS)].decode(
                "utf-8", errors="replace"
            )
            sk = _classify_code_call(resolved + "(", txt) if resolved else None
            out.append((sk, txt))
    return out


def extract_flat_molot_m3_sequence(pkg: PackageSnapshot) -> list[list[str]]:
    """Extract MOLOT-M3-style per-file identifier-scrubbed flat sequences (no Bash hooks or cross-file taint)."""
    raw_paths = [p for p in pkg.files if _detect_lang(p) in ("js", "ts", "py")]
    digests: dict[str, str] = {}
    parsed_cache: dict[str, tuple[Any, Node, bytes] | None] = {}
    for p in raw_paths:
        dig, p_obj = _file_canonical_ast_digest_with_tree(p, pkg.files[p])
        digests[p] = dig
        parsed_cache[p] = p_obj

    hook_target_set = _extract_hook_target_paths(pkg)
    entry_names = {"setup.py", "__init__.py", "index.js", "index.ts"}
    code_paths = sorted(
        raw_paths,
        key=lambda p: (
            0 if p in hook_target_set else (1 if posixpath.basename(p).lower() in entry_names else 2),
            digests[p],
        ),
    )[:MAX_MOLOT_FILES]

    seqs: list[list[str]] = []
    for p in code_paths:
        lang = _detect_lang(p)
        assert lang is not None
        p_obj = parsed_cache[p]
        if p_obj is None:
            tree, root, src_b = _parse_with_bytes(lang, pkg.files[p])
        else:
            tree, root, src_b = p_obj
        _ = tree
        file_tokens: list[str] = ["FILE_START"]
        for sk, txt in _extract_file_call_events(root, src_b, lang):
            if len(file_tokens) >= MAX_MOLOT_TOKENS_PER_FILE:
                break
            if sk is None:
                file_tokens.append("UNMAPPED_PAD")
            else:
                file_tokens.append(f"CALL_{sk}")
                if len(file_tokens) < MAX_MOLOT_TOKENS_PER_FILE:
                    if _URL_RE.search(txt):
                        file_tokens.append("ARG_URL_LITERAL")
                    elif _IP_RE.search(txt):
                        file_tokens.append("ARG_IP_LITERAL")
                    elif "env" in txt.lower():
                        file_tokens.append("ARG_ENV_REF")
                    else:
                        file_tokens.append("ARG_OTHER")
        seqs.append(file_tokens[:MAX_MOLOT_TOKENS_PER_FILE])
    return seqs


def extract_cerebro_scrubbed_sequence(pkg: PackageSnapshot) -> list[str]:
    """Extract entry-prioritized identifier-scrubbed call sequence (`Arm-3 Cerebro`, 2309.02637v2)."""
    raw_paths = [p for p in pkg.files if _detect_lang(p) in ("js", "ts", "py")]
    digests: dict[str, str] = {}
    parsed_cache: dict[str, tuple[Any, Node, bytes] | None] = {}
    for p in raw_paths:
        dig, p_obj = _file_canonical_ast_digest_with_tree(p, pkg.files[p])
        digests[p] = dig
        parsed_cache[p] = p_obj

    hook_target_set = _extract_hook_target_paths(pkg)
    entry_names = {"setup.py", "__init__.py", "index.js", "index.ts"}
    code_paths = sorted(
        raw_paths,
        key=lambda p: (
            0 if p in hook_target_set else (1 if posixpath.basename(p).lower() in entry_names else 2),
            digests[p],
        ),
    )

    tokens: list[str] = []
    for p in code_paths:
        if len(tokens) >= MAX_MOLOT_TOKENS_PER_FILE:
            break
        lang = _detect_lang(p)
        assert lang is not None
        p_obj = parsed_cache[p]
        if p_obj is None:
            tree, root, src_b = _parse_with_bytes(lang, pkg.files[p])
        else:
            tree, root, src_b = p_obj
        _ = tree
        tokens.append("FILE_START")
        for sk, _ in _extract_file_call_events(root, src_b, lang):
            if len(tokens) >= MAX_MOLOT_TOKENS_PER_FILE:
                break
            if sk is not None:
                tokens.append(f"CALL_{sk}")
    return tokens[:MAX_MOLOT_TOKENS_PER_FILE]


def extract_malguard_tac_bag_features(tac_dict_or_graph: TACGraph | dict[str, Any]) -> list[float]:
    """Extract 39-dim size-shortcut-free MalGuard-style TAC-Graph bag-of-stats vector."""
    if isinstance(tac_dict_or_graph, TACGraph):
        node_types = tac_dict_or_graph.node_types
        node_features = tac_dict_or_graph.node_features
        edge_types = tac_dict_or_graph.edge_types
    else:
        node_types = tac_dict_or_graph["node_types"]
        node_features = tac_dict_or_graph["node_features"]
        edge_types = tac_dict_or_graph["edge_types"]

    nt_counts = [0.0] * len(NODE_TYPES)
    for t in node_types:
        ti = int(t)
        if 0 <= ti < len(NODE_TYPES):
            nt_counts[ti] += 1.0

    et_counts = [0.0] * len(EDGE_TYPES)
    for e in edge_types:
        ei = int(e)
        if 0 <= ei < len(EDGE_TYPES):
            et_counts[ei] += 1.0

    fdim = len(FEATURE_NAMES)
    if node_features:
        arr = np.asarray(node_features, dtype=np.float64)
        mean_feats = [round(float(x), 6) for x in arr.mean(axis=0).tolist()]
        max_feats = [round(float(x), 6) for x in arr.max(axis=0).tolist()]
    else:
        mean_feats = [0.0] * fdim
        max_feats = [0.0] * fdim
    return nt_counts + et_counts + mean_feats + max_feats


def extract_shortcut_features(pkg: PackageSnapshot, graph: TACGraph | None = None) -> list[float]:
    """Return 6-dim size/hook/count shortcut features for `Arm-1 Shortcut-Only` baseline."""
    file_count = len(pkg.files)
    total_bytes = sum(len(v.encode("utf-8", errors="replace")) for v in pkg.files.values())
    scripts = _extract_pkg_scripts(pkg.files)
    has_setup_py = any(posixpath.basename(p).lower() == "setup.py" and pkg.files[p].strip() for p in pkg.files)
    has_install_hook = 1.0 if (scripts or has_setup_py) else 0.0
    code_files = [p for p in pkg.files if _detect_lang(p) in ("js", "ts", "py")]
    has_shell_only_hook = 1.0 if (scripts and not code_files) else 0.0
    g = graph if graph is not None else build_tac_graph(pkg)
    n_slice_nodes = len(g.node_types)
    max_line_len = max(
        (len(ln) for txt in pkg.files.values() for ln in txt.splitlines()),
        default=0,
    )
    return [
        float(file_count),
        math.log1p(total_bytes),
        has_install_hook,
        has_shell_only_hook,
        float(n_slice_nodes),
        math.log1p(max_line_len),
    ]


def _canonical_ast_tokens_from_root(root: Node) -> list[str]:
    tokens: list[str] = []
    stack: list[Node] = [root]
    skip_types = {"comment", "line_comment", "block_comment"}
    id_types = {"identifier", "property_identifier", "shorthand_property_identifier", "variable_name"}
    str_types = {"string", "string_fragment", "template_string", "raw_string"}
    num_types = {"number", "integer", "float"}
    while stack:
        n = stack.pop()
        nt = n.type
        if nt in skip_types:
            continue
        if nt in id_types:
            tokens.append("<ID>")
        elif nt in str_types:
            tokens.append("<STR>")
        elif nt in num_types:
            tokens.append("<NUM>")
        else:
            tokens.append(nt)
        stack.extend(reversed(n.children))
    return tokens


def _canonical_ast_tokens(lang: str, text: str) -> list[str]:
    tree, root, _ = _parse_with_bytes(lang, text)
    _ = tree
    return _canonical_ast_tokens_from_root(root)


def compute_type3_ast_signature(pkg: PackageSnapshot, n_hashes: int = 64) -> tuple[str, np.ndarray]:
    """Compute canonical Type-3 AST 3-gram MinHash vector (`uint64[n_hashes]`) + deterministic hex digest."""
    shingle_tuples: set[tuple[str, ...]] = set()
    scripts = _extract_pkg_scripts(pkg.files)
    for hook in LIFECYCLE_HOOKS:
        if hook in scripts:
            toks = _canonical_ast_tokens("bash", scripts[hook])
            if len(toks) <= 3:
                shingle_tuples.add(tuple(toks))
            else:
                shingle_tuples.update(zip(toks, toks[1:], toks[2:]))

    for path in sorted(pkg.files):
        lang = _detect_lang(path)
        if lang is None:
            continue
        toks = _canonical_ast_tokens(lang, pkg.files[path])
        if len(toks) <= 3:
            shingle_tuples.add(tuple(toks))
        else:
            shingle_tuples.update(zip(toks, toks[1:], toks[2:]))

    if shingle_tuples:
        shingles = [("\0".join(t)).encode("utf-8") for t in shingle_tuples]
    else:
        shingles = [b"<EMPTY_PKG>"]

    a, b = _minhash_params(n_hashes)
    sig = np.full(n_hashes, np.iinfo(np.uint64).max, dtype=np.uint64)
    h_arr = np.fromiter(
        (int.from_bytes(hashlib.blake2b(sh, digest_size=8).digest(), "little") for sh in shingles),
        dtype=np.uint64,
        count=len(shingles),
    )
    with np.errstate(over="ignore"):
        for start in range(0, len(h_arr), 4096):
            hc = h_arr[start : start + 4096]
            cand = hc[:, None] * a[None, :] + b[None, :]
            sig = np.minimum(sig, cand.min(axis=0))
    hex_id = hashlib.blake2b(sig.tobytes(), digest_size=16).hexdigest()
    return hex_id, sig


def cluster_type3_packages(packages: list[PackageSnapshot], threshold: float = 0.70) -> list[str]:
    """Cluster packages by MinHash Jaccard similarity >= threshold via deterministic Union-Find."""
    n = len(packages)
    sigs = [compute_type3_ast_signature(p) for p in packages]
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            jacc = float(np.mean(sigs[i][1] == sigs[j][1]))
            if jacc >= threshold:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    if ri < rj:
                        parent[rj] = ri
                    else:
                        parent[ri] = rj

    return [f"t3c_{sigs[_find(i)][0]}" for i in range(n)]


def assert_zero_omcbench_overlap(
    train_val_records: list[dict[str, Any]],
    omcbench_records: list[dict[str, Any]],
) -> None:
    """Enforce `B-P5R-1`: strictly zero pkg-name, file SHA-256, or Type-3 cluster overlap."""
    tv_names = {str(r["package_name"]).strip().lower() for r in train_val_records if r.get("package_name")}
    tv_shas = {str(s) for r in train_val_records for s in r.get("file_sha256s", [])}
    tv_clusters = {str(r["cluster_id"]) for r in train_val_records if r.get("cluster_id")}

    for ext in omcbench_records:
        name = str(ext.get("package_name", "")).strip().lower()
        if name and name in tv_names:
            raise ValueError(f"OMCBench package name overlap leaked into train/val: {name}")
        for fsha in ext.get("file_sha256s", []):
            if str(fsha) in tv_shas:
                raise ValueError(f"OMCBench file SHA-256 overlap leaked into train/val: {fsha}")
        cid = str(ext.get("cluster_id", ""))
        if cid and cid in tv_clusters:
            raise ValueError(f"OMCBench Type-3 cluster overlap leaked into train/val: {cid}")
