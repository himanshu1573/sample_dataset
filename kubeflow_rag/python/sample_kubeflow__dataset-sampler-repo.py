#!/usr/bin/env python3
"""
sample_kubeflow.py — Kubeflow RAG Miniature Dataset Sampler (v3)

Creates a representative mini-version of the Kubeflow repo by:
  1. Covering as many top-level components as possible
  2. Enforcing global extension quotas so the output has a realistic
     mix of source code, docs, configs, and build files
  3. Scoring files by structural importance (entry points, READMEs,
     controllers, configs get priority over random deep-nested files)
  4. Skipping vendor, test-fixture, generated, and hidden directories

Usage:
    python sample_kubeflow.py
"""

import os
import json
import math
import shutil
import random
from pathlib import Path
from collections import defaultdict

# ──────────────────────────────────────────────
# INPUT VARIABLES — change these as needed
# ──────────────────────────────────────────────
REPO_PATH = "/Users/himanshup/KubeFlow"
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kubeflow_rag")

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
TOTAL_TARGET = 180
MIN_SIZE = 200          # bytes
MAX_SIZE = 50 * 1024    # 50 KB

# Global extension quotas — ensures a realistic mix
EXTENSION_QUOTAS = {
    ".go":   35,    # core Kubeflow is written in Go
    ".py":   35,    # SDKs, pipelines, ML code
    ".yaml": 25,    # k8s manifests, configs, custom resources (includes .yml)
    ".md":   18,    # docs (READMEs, proposals, guides)
    ".sh":   10,    # build/deploy scripts
    ".ts":    8,    # dashboard frontend (includes .tsx)
    ".json":  6,    # config/schema files
    ".proto": 5,    # API definitions
    ".txt":   4,    # requirements, docs
    ".css":   2,    # frontend styling
    ".html":  2,    # templates
    # extensionless important files handled separately:
    "Makefile":   8,
    "Dockerfile": 8,
}
# Remaining slots up to TOTAL_TARGET are filled with best available

# Directories to skip entirely
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".tox", ".eggs",
    "dist", "build", "vendor", "third_party", "testdata",
    ".cache", ".mypy_cache", ".pytest_cache", "coverage",
    "sampler",   # don't sample ourselves
}

SKIP_DIR_SUBSTRINGS = {"vendor", "zz_generated", "mocks", ".venv", "venv"}

# Extensions we care about
IMPORTANT_EXTENSIONS = {
    ".py", ".go", ".md", ".yaml", ".yml", ".sh", ".txt",
    ".json", ".toml", ".cfg", ".ini", ".proto", ".ts", ".tsx",
    ".jsx", ".js", ".html", ".css", ".rs", ".sql"
}

# ──────────────────────────────────────────────
# FILE IMPORTANCE SCORING
# ──────────────────────────────────────────────

IMPORTANT_FILENAMES = {
    "README.md": 60,
    "CONTRIBUTING.md": 40,
    "OWNERS": 30,
    "Makefile": 50,
    "Dockerfile": 55,
    "docker-compose.yml": 50,
    "docker-compose.yaml": 50,
    "go.mod": 55,
    "setup.py": 60,
    "setup.cfg": 45,
    "pyproject.toml": 50,
    "requirements.txt": 45,
    "kustomization.yaml": 55,
    "kustomization.yml": 55,
    "values.yaml": 45,
    "Chart.yaml": 45,
}

IMPORTANT_NAME_PATTERNS = {
    "main": 70,
    "controller": 65,
    "operator": 65,
    "reconciler": 65,
    "manager": 60,
    "server": 58,
    "handler": 55,
    "pipeline": 60,
    "config": 55,
    "deploy": 55,
    "api": 55,
    "client": 50,
    "model": 50,
    "schema": 50,
    "service": 50,
    "component": 50,
    "cmd": 55,
    "types": 50,
    "util": 40,
    "version": 40,
    "__init__": 35,
    "constants": 40,
    "routes": 45,
}

# Depth bonus: shallower = more structurally important
DEPTH_BONUS = [35, 25, 18, 12, 6, 3, 1]


def normalise_ext(filename: str, ext: str) -> str:
    """Normalise extension for quota bucketing."""
    if not ext:
        # Extensionless files are bucketed by name
        if filename in ("Makefile", "Dockerfile"):
            return filename
        return ""
    if ext == ".yml":
        return ".yaml"
    if ext in (".tsx", ".jsx"):
        return ".ts"
    return ext


def score_file(rel_path: str, filename: str, size: int) -> int:
    """Score a file's structural importance (higher = pick first)."""
    score = 10  # baseline

    # Exact filename match
    if filename in IMPORTANT_FILENAMES:
        score += IMPORTANT_FILENAMES[filename]

    # Name pattern match
    lower_name = filename.lower()
    best_pattern_bonus = 0
    for pattern, bonus in IMPORTANT_NAME_PATTERNS.items():
        if pattern in lower_name:
            best_pattern_bonus = max(best_pattern_bonus, bonus)
    score += best_pattern_bonus

    # Depth bonus
    depth = rel_path.count(os.sep)
    if depth < len(DEPTH_BONUS):
        score += DEPTH_BONUS[depth]

    # Extension bonus — source code is most valuable
    ext = Path(filename).suffix.lower()
    if ext in (".go",):
        score += 20
    elif ext in (".py",):
        score += 18
    elif ext in (".proto",):
        score += 15
    elif ext in (".yaml", ".yml"):
        score += 12
    elif ext in (".ts", ".tsx", ".js", ".jsx"):
        score += 10
    elif ext in (".sh",):
        score += 8
    elif ext in (".md",):
        score += 5

    # Penalise test files (still want some but deprioritise)
    if "test" in lower_name or "_test" in lower_name or "spec" in lower_name:
        score -= 15

    # Bonus for meaty files
    if 1000 < size < 20000:
        score += 5

    return score


# ──────────────────────────────────────────────
# DIRECTORY FILTERING
# ──────────────────────────────────────────────

def should_skip_dir(dirname: str) -> bool:
    if dirname in SKIP_DIRS:
        return True
    if dirname.startswith("."):
        return True
    lower = dirname.lower()
    for sub in SKIP_DIR_SUBSTRINGS:
        if sub in lower:
            return True
    if lower.endswith(".egg-info"):
        return True
    return False


# ──────────────────────────────────────────────
# FLAT-NAME BUILDER
# ──────────────────────────────────────────────

def build_sampled_name(rel_path: str) -> str:
    """
    Convert a relative path into a flat, collision-free filename.
    Example:  sdk/python/pipeline.py  ->  pipeline__sdk__python.py
    """
    p = Path(rel_path)
    stem = p.stem
    ext = p.suffix
    parent = str(p.parent)
    if parent == ".":
        return p.name
    dir_tag = parent.replace(os.sep, "__").replace("/", "__")
    return f"{stem}__{dir_tag}{ext}"


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main() -> None:
    repo = Path(REPO_PATH).resolve()
    output = Path(OUTPUT_PATH).resolve()

    if not repo.is_dir():
        print(f"ERROR: REPO_PATH does not exist: {repo}")
        return

    # ── Phase 1: Discover all candidate files ──────────────
    # Stored as: ext_bucket -> component -> [files]
    all_files: list[dict] = []

    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d)]

        for fname in filenames:
            full = os.path.join(dirpath, fname)
            try:
                size = os.path.getsize(full)
            except OSError:
                continue

            if size < MIN_SIZE or size > MAX_SIZE:
                continue

            ext = Path(fname).suffix.lower()
            if ext and ext not in IMPORTANT_EXTENSIONS:
                continue
            if not ext:
                if fname not in ("Makefile", "Dockerfile", "OWNERS", "LICENSE", "Procfile"):
                    continue

            rel = os.path.relpath(full, repo)
            parts = Path(rel).parts
            component = parts[0] if len(parts) > 1 else "__root__"
            norm_ext = normalise_ext(fname, ext)
            importance = score_file(rel, fname, size)

            all_files.append({
                "full": full,
                "rel": rel,
                "ext": ext if ext else fname,
                "norm_ext": norm_ext,
                "size": size,
                "score": importance,
                "component": component,
            })

    # ── Phase 2: Group by normalised extension ────────────
    by_ext: dict[str, list[dict]] = defaultdict(list)
    for f in all_files:
        by_ext[f["norm_ext"]].append(f)

    # Sort each bucket by score descending
    for ext in by_ext:
        by_ext[ext].sort(key=lambda f: f["score"], reverse=True)

    # ── Phase 3: Fill quotas with component spread ────────
    sampled: list[dict] = []
    sampled_set: set = set()       # track by full path
    component_count: dict[str, int] = defaultdict(int)

    def pick_with_spread(candidates: list[dict], n: int) -> list[dict]:
        """
        Pick n files from candidates, spreading across components.
        Within each component, pick highest-scored files first.
        """
        if len(candidates) <= n:
            return candidates

        # Group by component
        by_comp: dict[str, list[dict]] = defaultdict(list)
        for f in candidates:
            if f["full"] not in sampled_set:
                by_comp[f["component"]].append(f)

        # Sort components: prefer those with fewer files already sampled
        comp_order = sorted(
            by_comp.keys(),
            key=lambda c: (component_count[c], -len(by_comp[c])),
        )

        picked: list[dict] = []
        # Round-robin across components
        round_idx = 0
        while len(picked) < n and comp_order:
            c = comp_order[round_idx % len(comp_order)]
            if by_comp[c]:
                picked.append(by_comp[c].pop(0))
            else:
                comp_order.remove(c)
                if not comp_order:
                    break
                round_idx = round_idx % len(comp_order)
                continue
            round_idx += 1

        return picked

    # Fill each quota
    for ext, quota in EXTENSION_QUOTAS.items():
        candidates = by_ext.get(ext, [])
        picks = pick_with_spread(candidates, quota)
        for f in picks:
            sampled.append(f)
            sampled_set.add(f["full"])
            component_count[f["component"]] += 1

    # ── Phase 4: Fill remaining slots with best unclaimed ─
    remaining = TOTAL_TARGET - len(sampled)
    if remaining > 0:
        unclaimed = [f for f in all_files if f["full"] not in sampled_set]
        # Sort by score, but strongly boost components with 0 representation
        for f in unclaimed:
            comp_boost = 50 if component_count[f["component"]] == 0 else 0
            f["_fill_score"] = f["score"] + comp_boost

        unclaimed.sort(key=lambda f: f["_fill_score"], reverse=True)
        picks = pick_with_spread(unclaimed, remaining)
        for f in picks:
            sampled.append(f)
            sampled_set.add(f["full"])
            component_count[f["component"]] += 1

    # ── Phase 5: Write output ────────────────────────────
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    # Extension to folder name mapping
    ext_to_folder = {
        ".py": "python",
        ".go": "go",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".md": "markdown",
        ".sh": "shell",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".js": "javascript",
        ".jsx": "javascript",
        ".json": "json",
        ".proto": "protobuf",
        ".txt": "text",
        ".css": "css",
        ".html": "html",
        "Makefile": "build",
        "Dockerfile": "build",
    }

    manifest: list[dict] = []
    used_names: set = set()

    for entry in sampled:
        new_name = build_sampled_name(entry["rel"])

        if new_name in used_names:
            stem = Path(new_name).stem
            ext_s = Path(new_name).suffix
            counter = 2
            while f"{stem}_{counter}{ext_s}" in used_names:
                counter += 1
            new_name = f"{stem}_{counter}{ext_s}"

        used_names.add(new_name)
        
        # Determine subfolder
        raw_ext = entry["ext"]
        folder_name = ext_to_folder.get(raw_ext, "other")
        target_dir = output / folder_name
        target_dir.mkdir(exist_ok=True)
        
        dest = target_dir / new_name
        shutil.copy2(entry["full"], dest)

        manifest.append({
            "sampled_filename": f"{folder_name}/{new_name}",
            "original_path": entry["full"],
            "extension": entry["ext"],
            "size_bytes": entry["size"],
            "component": entry["component"],
            "importance_score": entry["score"],
        })

    # Write manifest
    manifest_path = output / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # ── Phase 6: Rich summary ────────────────────────────
    ext_counts: dict[str, int] = defaultdict(int)
    comp_counts: dict[str, int] = defaultdict(int)
    for m in manifest:
        # Extract extension from filename in manifest if needed, 
        # but we already have the m["extension"] field.
        ext_counts[m["extension"]] += 1
        comp_counts[m["component"]] += 1

    W = 55
    print()
    print("┌" + "─" * W + "┐")
    print("│" + "  Kubeflow RAG Mini-Repo — Sampling Summary".center(W) + "│")
    print("├" + "─" * W + "┤")
    print("│" + f"  Output Root: {str(output)}".ljust(W) + "│")
    print("├" + "─" * W + "┤")
    print("│" + "  FOLDERS CREATED:".ljust(W) + "│")
    active_folders = sorted({ext_to_folder.get(e, "other") for e in ext_counts})
    for folder in active_folders:
        print("│" + f"   📂 {folder}/".ljust(W) + "│")
    print("├" + "─" * W + "┤")
    print("│" + "  BY EXTENSION".ljust(W) + "│")
    print("├" + "─" * W + "┤")
    for ext in sorted(ext_counts, key=lambda e: ext_counts[e], reverse=True):
        label = ext if ext else "(none)"
        line = f"   {label:<14} {ext_counts[ext]:>3} files"
        print("│" + line.ljust(W) + "│")
    print("├" + "─" * W + "┤")
    total = len(manifest)
    comps = len(comp_counts)
    exts = len(ext_counts)
    print("│" + f"   TOTAL: {total} files | {comps} components | {exts} extensions".ljust(W) + "│")
    print("└" + "─" * W + "┘")
    print()

    # Show example organized paths
    print("  Structure Example:")
    for m in manifest[:5]:
        print(f"    • {m['sampled_filename']}")
    print("    ...")
    print()


if __name__ == "__main__":
    main()
