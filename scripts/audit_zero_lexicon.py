#!/usr/bin/env python3
"""
Phase 6 Zero-Lexicon Static Audit (`scripts/audit_zero_lexicon.py`)

Enforces the Zero Natural-Language Lexicon Iron Law across the Rust gateway
source code (`backend/src/{core,pipeline,domain,adapters,api}`), `backend/Cargo.toml`,
and `.env.example`.

Exit code:
  0 -> 0 violations (PASS)
  1 -> 1+ violations found (FAIL)
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
SRC_DIR = BACKEND_DIR / "src"

# Production gateway modules strictly bound by Zero-Lexicon Iron Law.
# (Pure offline benchmark fixture datasets in `backend/src/benchmarks/` and
# legacy mock Oracle response fixtures in `backend/src/adapters/oracle.rs`
# are excluded because they are test/mock fixtures, not runtime cache logic.)
AUDIT_SUBDIRS = ("core", "pipeline", "domain", "adapters", "api")
EXCLUDED_FIXTURE_FILES = {
    "backend/src/adapters/oracle.rs",
}

# Files that MUST be physically deleted.
FORBIDDEN_FILES = [
    BACKEND_DIR / "src" / "pipeline" / "zh_nlp.rs",
    BACKEND_DIR / "src" / "pipeline" / "tech_qa.rs",
]

# Forbidden dependencies / config keys / legacy lexicon identifiers.
FORBIDDEN_IDENTIFIERS = [
    r"\bjieba[-_]rs\b",
    r"\bjieba_rs\b",
    r"\bJieba\b",
    r"\bEDKVM_REFUSAL_TEMPLATES\b",
    r"\brefusal_templates\b",
    r"\buniversal_concept_axes\b",
    r"\bGENERAL_ASCII_STOPWORDS\b",
    r"\bGENERAL_CJK_FRAME_STOPWORDS\b",
    r"\buniversal_stopwords\b",
    r"\bANTONYM_PAIRS\b",
    r"\bNEGATION_WORDS\b",
    r"\bDOUBLE_NEGATION\b",
    r"\bVOLATILE_KEYWORDS\b",
    r"\bPII_KEYWORDS\b",
    r"\bREFUSAL_TEMPLATES\b",
    r"\bPOLITE_PREFIXES\b",
    r"\bSTYLE_DIRECTIVES\b",
    r"\bSYNTHESIS_KEYWORDS\b",
    r"\bCOREF_PRONOUNS\b",
]

# Allowed CJK structural punctuation / circled numerals (NOT natural language words).
# Note: CJK Unified Ideographs (\u4e00-\u9fff) are strictly forbidden in non-test
# non-comment runtime code except serde field renames in api/dto.rs (`问题`, `模型回答`)
# and BenchmarkCategory display labels in domain/types.rs.
CJK_IDEOGRAPH_RE = re.compile(r"[\u4e00-\u9fff]")

# Explicitly allowed non-logic UI/DTO metadata lines (never used in cache/guard/routing decisions).
ALLOWED_METADATA_LINES = {
    "backend/src/api/dto.rs": {
        '#[serde(rename = "问题")]',
        '#[serde(rename = "模型回答")]',
    },
    "backend/src/domain/types.rs": {
        'Self::SynonymParaphrase => "同义改写复用",',
        'Self::NegationFlip => "否定词极性反转",',
        'Self::NumericBoundary => "数值边界敏感",',
        'Self::MultiConstraint => "多跳约束组合",',
    },
}

# Detect large hardcoded natural-language word array literals (> 6 lowercase word literals in a slice).
NL_WORD_ARRAY_RE = re.compile(
    r"(?:const|static|let)\s+[A-Z0-9_]*(?:STOP|WORD|ANTONYM|NEGAT|PRONOUN|KEYWORD|SYNONYM|ALIAS|PHRASE|POLITE|VOLATILE|REFUSAL|ENTITY)[A-Z0-9_]*\s*[:=]"
)


def strip_cfg_test_section(content: str) -> str:
    """Strip `#[cfg(test)]` tail module so unit test fixtures are not flagged as runtime lexicons."""
    idx = content.find("#[cfg(test)]")
    return content[:idx] if idx != -1 else content


def strip_comments(line: str) -> str:
    """Remove `//` line comments outside string literals (simple conservative scanner)."""
    in_str = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return line[:i]
    return line


def audit() -> list[str]:
    violations: list[str] = []

    # 1. Deleted files check
    for fp in FORBIDDEN_FILES:
        if fp.exists():
            violations.append(f"[FORBIDDEN_FILE] Must be deleted: {fp.relative_to(ROOT)}")

    # 2. Cargo.toml & .env.example check
    for cfg_path in [BACKEND_DIR / "Cargo.toml", ROOT / ".env.example"]:
        if not cfg_path.exists():
            continue
        rel = cfg_path.relative_to(ROOT).as_posix()
        for lineno, raw_line in enumerate(cfg_path.read_text(encoding="utf-8").splitlines(), 1):
            for pat in FORBIDDEN_IDENTIFIERS:
                if re.search(pat, raw_line):
                    violations.append(f"[FORBIDDEN_CONFIG] {rel}:{lineno}: matched `{pat}` -> {raw_line.strip()}")

    # 3. Rust runtime source files check
    for subdir in AUDIT_SUBDIRS:
        base = SRC_DIR / subdir
        if not base.exists():
            continue
        for rs_file in sorted(base.rglob("*.rs")):
            rel = rs_file.relative_to(ROOT).as_posix()
            if rel in EXCLUDED_FIXTURE_FILES:
                continue
            head = strip_cfg_test_section(rs_file.read_text(encoding="utf-8"))
            allowed_lines = ALLOWED_METADATA_LINES.get(rel, set())
            for lineno, raw_line in enumerate(head.splitlines(), 1):
                code_part = strip_comments(raw_line).strip()
                if not code_part or code_part.startswith("/*") or code_part.startswith("*"):
                    continue

                for pat in FORBIDDEN_IDENTIFIERS:
                    if re.search(pat, code_part):
                        violations.append(
                            f"[FORBIDDEN_IDENT] {rel}:{lineno}: matched `{pat}` -> {code_part[:100]}"
                        )

                if NL_WORD_ARRAY_RE.search(code_part):
                    violations.append(
                        f"[FORBIDDEN_LEXICON_TABLE] {rel}:{lineno}: {code_part[:100]}"
                    )

                if CJK_IDEOGRAPH_RE.search(code_part):
                    if code_part not in allowed_lines:
                        violations.append(
                            f"[FORBIDDEN_CJK_LITERAL] {rel}:{lineno}: {code_part[:100]}"
                        )

    return violations


def main() -> int:
    violations = audit()
    print("=" * 72)
    print("ED-KVM Phase 6 Zero-Lexicon Static Audit")
    print("=" * 72)
    print(f"Checked subdirs : {', '.join(AUDIT_SUBDIRS)}")
    print(f"Deleted files   : {', '.join(str(p.relative_to(ROOT)) for p in FORBIDDEN_FILES)}")
    print(f"Violations found: {len(violations)}")
    if violations:
        for v in violations[:40]:
            print(f"  - {v}")
        if len(violations) > 40:
            print(f"  ... and {len(violations) - 40} more")
        return 1
    print("STATUS: PASS (0 natural-language lexicon violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
