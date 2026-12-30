#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Inventory The Last of Us Remastered 1.11 PAK geometry and existing model LODs.

Read-only first pass: reports GEOMETRY_1 resources, their declared LOD counts, submesh names,
and vertex/triangle totals. If submesh names contain ShapeN, totals are grouped by that LOD.
It does not modify game assets.

Examples (from the repository root):
  python tools/tlou_mesh_audit.py --name actor
  python tools/tlou_mesh_audit.py path/to/world-hunter-city.psarc --name building
  python tools/tlou_mesh_audit.py path/to/extracted/paks --json lod-audit.json

With no positional input, scans patch.psarc and build/ps4/main/*.psarc under --game.
The default game folder is the one next to the repository (CUSA00552).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import tlou_find_shader
from tlou_pak_materials import Pak, items

ITEM_PADDING = 32  # legacy PS4 PAK resource header used by Remastered (0xA79)
SUBMESH_BYTES = 176
MAX_SUBMESHES = 100_000
MAX_LODS = 256
SHAPE_RE = re.compile(r"Shape(\d+)", re.IGNORECASE)


def safe_text(pak: Pak, address: int | None) -> str:
    if address is None:
        return ""
    try:
        return pak.text(address, 512) or ""
    except (IndexError, ValueError, UnicodeError):
        return ""


def inspect_pak(data: bytes, source: str) -> list[dict]:
    """Read geometry descriptors from one legacy Naughty Dog PS4 .pak."""
    pak = Pak(data)
    out: list[dict] = []
    for item_at, kind in items(pak):
        if kind != "GEOMETRY_1":
            continue
        geometry_at = item_at + ITEM_PADDING
        if geometry_at + 112 > len(data):
            continue
        fields = struct.unpack_from("<10I", data, geometry_at)
        version, foreground, submesh_count, lod_count = fields[:4]
        if submesh_count > MAX_SUBMESHES or lod_count > MAX_LODS:
            continue
        submeshes_at = pak.pointers.get(geometry_at + 40)
        if submesh_count and (submeshes_at is None or submeshes_at < 0 or
                              submeshes_at + SUBMESH_BYTES * submesh_count > len(data)):
            continue

        page = next((p for p in pak.pages if p[0] <= item_at < p[0] + p[1]), None)
        page_start = page[0] if page else 0
        resource_name_rel = struct.unpack_from("<Q", data, item_at)[0]
        resource_name = safe_text(pak, page_start + resource_name_rel) if page else ""

        submeshes = []
        by_shape: dict[str, dict[str, int]] = {}
        total_vertices = total_indices = 0
        for index in range(submesh_count):
            record = submeshes_at + SUBMESH_BYTES * index
            name_at = pak.pointers.get(record + 8)
            name = safe_text(pak, name_at) or f"submesh_{index}"
            vertices = struct.unpack_from("<I", data, record + 36)[0]
            indices = struct.unpack_from("<I", data, record + 40)[0]
            if vertices > 20_000_000 or indices > 60_000_000:
                continue
            total_vertices += vertices
            total_indices += indices
            match = SHAPE_RE.search(name)
            shape = f"LOD {int(match.group(1))}" if match else "unclassified"
            group = by_shape.setdefault(shape, {"submeshes": 0, "vertices": 0, "indices": 0})
            group["submeshes"] += 1
            group["vertices"] += vertices
            group["indices"] += indices
            submeshes.append({"name": name, "vertices": vertices, "indices": indices,
                              "triangles": indices // 3,
                              "shape_lod": int(match.group(1)) if match else None})

        out.append({
            "source": source,
            "resource": resource_name or f"GEOMETRY_1@{item_at:#x}",
            "geometry_offset": item_at,
            "version": version,
            "foreground": bool(foreground),
            "declared_lods": lod_count,
            "submesh_count": submesh_count,
            "vertices_all_lods": total_vertices,
            "triangles_all_lods": total_indices // 3,
            "shape_lods": {
                name: {**counts, "triangles": counts["indices"] // 3}
                for name, counts in sorted(by_shape.items())
            },
            "submeshes": submeshes,
        })
    return out


def paks_from_input(path: Path) -> Iterator[tuple[str, bytes]]:
    if path.is_dir():
        for pak_path in sorted(path.rglob("*.pak")):
            try:
                yield str(pak_path), pak_path.read_bytes()
            except OSError as exc:
                print(f"WARNING: cannot read {pak_path}: {exc}", file=sys.stderr)
    elif path.suffix.lower() == ".pak":
        yield str(path), path.read_bytes()
    elif path.suffix.lower() == ".psarc":
        for name, read in tlou_find_shader.psarc_entries(path):
            if name.lower().endswith(".pak"):
                yield f"{path}:{name}", read()
    else:
        raise ValueError(f"input must be a .pak, .psarc, or directory: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", type=Path,
                        help="one or more .pak files, .psarc archives, or extracted directories")
    parser.add_argument("--game", type=Path, default=ROOT.parent / "CUSA00552",
                        help="game folder containing build/ps4/main/*.psarc")
    parser.add_argument("--name", help="only show PAK paths or geometry resource names containing this text")
    parser.add_argument("--lods-only", action="store_true",
                        help="only show geometry resources declaring more than one LOD")
    parser.add_argument("--max-paks", type=int, default=0,
                        help="stop after this many PAK files (0 means no limit)")
    parser.add_argument("--json", type=Path, help="also write the complete report as JSON")
    args = parser.parse_args()

    inputs = args.inputs or tlou_find_shader.packages(args.game)
    if not inputs:
        parser.error(f"no PSARC packages found under {args.game}; pass a PSARC, PAK, or extracted directory")

    report: list[dict] = []
    pak_count = geometry_count = 0
    needle = args.name.lower() if args.name else None
    for input_path in inputs:
        try:
            for source, data in paks_from_input(input_path):
                pak_count += 1
                try:
                    records = inspect_pak(data, source)
                except (ValueError, IndexError, OverflowError) as exc:
                    print(f"WARNING: skipped {source}: {exc}", file=sys.stderr)
                    records = []
                for record in records:
                    if needle and needle not in source.lower() and needle not in record["resource"].lower():
                        continue
                    if args.lods_only and record["declared_lods"] <= 1:
                        continue
                    report.append(record)
                    geometry_count += 1
                if args.max_paks and pak_count >= args.max_paks:
                    break
        except (OSError, ValueError) as exc:
            print(f"WARNING: {exc}", file=sys.stderr)
        if args.max_paks and pak_count >= args.max_paks:
            break

    for record in report:
        print(f"\n{record['source']}\n  {record['resource']}")
        print(f"    declared LODs: {record['declared_lods']} | submeshes: {record['submesh_count']} | "
              f"foreground: {'yes' if record['foreground'] else 'no'}")
        print(f"    combined geometry (all LODs): {record['vertices_all_lods']:,} vertices, "
              f"{record['triangles_all_lods']:,} triangles")
        for lod, counts in record["shape_lods"].items():
            print(f"    {lod}: {counts['submeshes']} submeshes, {counts['vertices']:,} vertices, "
                  f"{counts['triangles']:,} triangles")
        if not record["shape_lods"] or set(record["shape_lods"]) == {"unclassified"}:
            names = ", ".join(sm["name"] for sm in record["submeshes"][:12])
            if len(record["submeshes"]) > 12:
                names += ", ..."
            print(f"    submesh names: {names or '(not readable)'}")

    print(f"\nScanned {pak_count} PAK files; found {geometry_count} matching geometry resources.")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"JSON report: {args.json}")
    return 0 if geometry_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
