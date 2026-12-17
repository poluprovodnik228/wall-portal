#!/usr/bin/env python3
"""Разбор логов диагностики Wall Portal.

Использование:
    python3 tools/parse_diag.py [файл ...] [--md] [--last N]

Читает строки диагностики из stdin (если файлы не указаны) или из файлов:
  * строки приложения:  [diag] fps=60 avg=58.5 scale=1.00 rt=936x527 radius=96 locked=false world=BlueMap
  * старый формат:      [fps] 59.8   /   [fps] fps=59.8   /   [fps] avg=59.8 ...

Нераспознанные строки (включая трекерные [diag] markers=... errPx=...) пропускаются.
Записи группируются по (world, radius, scale, rt), для каждой группы считается
count, min/median/mean/max fps.

Опции:
    --md       вывести готовую Markdown-таблицу
    --last N   учитывать только последние N записей

Примеры:
    WP_DIAG=1 ./target/release/wall-portal 2>&1 | python3 tools/parse_diag.py
    python3 tools/parse_diag.py runtime.log --last 200 --md
"""

import argparse
import re
import statistics
import sys
from collections import OrderedDict

DIAG_TAG = "[diag]"
FPS_TAG = "[fps]"

KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(\S+)")
NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
FPS_VALUE_RE = re.compile(r"(?:fps|avg)\s*[=:]\s*(\d+(?:\.\d+)?)")

GROUP_FIELDS = ("world", "radius", "scale", "rt")


def parse_line(line):
    """Возвращает запись {fps, world, radius, scale, rt} или None."""
    line = line.strip()
    if not line:
        return None

    if DIAG_TAG in line:
        fields = dict(KV_RE.findall(line.split(DIAG_TAG, 1)[1]))
        # Трекерный [diag] (markers=..., errPx=...) не содержит fps.
        if "fps" not in fields:
            return None
        try:
            fps = float(fields["fps"])
        except ValueError:
            return None
        return {
            "fps": fps,
            "world": fields.get("world", "?"),
            "radius": fields.get("radius", "?"),
            "scale": fields.get("scale", "?"),
            "rt": fields.get("rt", "?"),
        }

    if FPS_TAG in line:
        tail = line.split(FPS_TAG, 1)[1]
        match = FPS_VALUE_RE.search(tail) or NUM_RE.search(tail)
        if not match:
            return None
        value = match.group(1) if match.groups() else match.group(0)
        return {
            "fps": float(value),
            "world": "?",
            "radius": "?",
            "scale": "?",
            "rt": "?",
        }

    return None


def sort_key(field, value):
    """Числовые поля сортируем как числа, '?' в конце."""
    if value == "?":
        return (2, "")
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, value)


def fmt(value):
    return "%.1f" % value


def stats(records):
    values = [r["fps"] for r in records]
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def group_records(records):
    groups = OrderedDict()
    for rec in records:
        key = tuple(rec[f] for f in GROUP_FIELDS)
        groups.setdefault(key, []).append(rec)
    ordered = sorted(
        groups.items(),
        key=lambda item: tuple(sort_key(f, v) for f, v in zip(GROUP_FIELDS, item[0])),
    )
    return ordered


def render_text(rows, total, skipped):
    print("Записей: %d, групп: %d, пропущено строк: %d" % (total, len(rows), skipped))
    if not rows:
        return
    headers = list(GROUP_FIELDS) + ["count", "min", "median", "mean", "max"]
    table = []
    for key, st in rows:
        table.append(list(key) + [str(st["count"]), fmt(st["min"]), fmt(st["median"]), fmt(st["mean"]), fmt(st["max"])])

    widths = [len(h) for h in headers]
    for row in table:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells):
        return "  ".join(cell.ljust(widths[i]) if i < len(GROUP_FIELDS) else cell.rjust(widths[i])
                         for i, cell in enumerate(cells)).rstrip()

    print(line(headers))
    print("  ".join("-" * w for w in widths))
    for row in table:
        print(line(row))


def render_markdown(rows):
    print("| world | radius | scale | rt | count | min fps | median fps | mean fps | max fps |")
    print("|:--|--:|--:|:--|--:|--:|--:|--:|--:|")
    for key, st in rows:
        world, radius, scale, rt = key
        print("| %s | %s | %s | %s | %d | %s | %s | %s | %s |" % (
            world, radius, scale, rt, st["count"],
            fmt(st["min"]), fmt(st["median"]), fmt(st["mean"]), fmt(st["max"]),
        ))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Разбор логов диагностики Wall Portal ([diag]/[fps]).",
    )
    parser.add_argument("files", nargs="*", help="файлы лога (по умолчанию stdin)")
    parser.add_argument("--md", action="store_true", help="вывести Markdown-таблицу")
    parser.add_argument("--last", type=int, metavar="N", help="только последние N записей")
    args = parser.parse_args(argv)

    if args.last is not None and args.last < 1:
        parser.error("--last должен быть >= 1")

    if args.files:
        handles = []
        try:
            for path in args.files:
                handles.append(open(path, "r", encoding="utf-8", errors="replace"))
            lines = [line for handle in handles for line in handle]
        finally:
            for handle in handles:
                handle.close()
    else:
        lines = sys.stdin

    records = []
    skipped = 0
    for line in lines:
        rec = parse_line(line)
        if rec is None:
            if line.strip():
                skipped += 1
            continue
        records.append(rec)

    if args.last is not None:
        records = records[-args.last:]

    if not records:
        sys.stderr.write("parse_diag: не найдено ни одной записи [diag]/[fps]\n")
        return 1

    rows = [(key, stats(group)) for key, group in group_records(records)]
    if args.md:
        render_markdown(rows)
    else:
        render_text(rows, len(records), skipped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
