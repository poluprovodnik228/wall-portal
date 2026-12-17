#!/usr/bin/env python3
"""fetch_bluemap.py - скачивание тайлов BlueMap-сервера в локальный кэш.

Чистый Python 3 (только stdlib). Кэш повторяет структуру сервера, поэтому
повторный запуск ничего не качает заново (уже скачанные файлы пропускаются).

Что скачивается:
  /settings.json                       -> <out>/settings.json
  /maps/<map>/settings.json            -> <out>/maps/<map>/settings.json
  /maps/<map>/textures.json            -> <out>/maps/<map>/textures.json (если нет; --no-textures отключает)
  hires  /maps/<map>/tiles/0/<path>.prbm -> <out>/maps/<map>/tiles/0/<path>.prbm
  LOD1   /maps/<map>/tiles/1/<path>.png  -> <out>/maps/<map>/tiles/1/<path>.png

--radius задаётся в ТАЙЛАХ hires вокруг тайла, содержащего точку (--x/--z в блоках).
--lod    задаёт радиус LOD1-тайлов (в тайлах LOD1, один тайл = lowres.tileSize блоков,
         для world это 500); --lod -1 отключает LOD1.

Примеры:
  # список карт сервера
  python3 tools/fetch_bluemap.py --list-maps

  # 3x3 hires-тайла + 3x3 LOD1 вокруг точки (-23, 92) карты world
  python3 tools/fetch_bluemap.py --url http://172.105.83.163:8100 \\
      --map world --x -23 --z 92 --radius 1 --lod 1 \\
      --out ~/.wall-portal/bluemap-cache

  # шире (5x5 hires): осторожно, тайл hires ~3.5 МБ
  python3 tools/fetch_bluemap.py --map world --x -23 --z 92 --radius 2 --out /tmp/bm

  # после скачивания собрать manifest.json (формат assets/bluemap/manifest.json),
  # чтобы движок мог читать <out>/maps/<map>/ как локальные ассеты
  python3 tools/fetch_bluemap.py --map world --x -23 --z 92 --radius 1 --manifest \\
      --y 122 --yaw 16 --pitch -14 --out /tmp/bm

  # самопроверка pathFromCoords/координат тайлов
  python3 tools/fetch_bluemap.py --selftest

Примечание: manifest.json кладётся в <out>/maps/<map>/ и ссылается на уже
скачанные файлы относительными путями (для lowres - "../tiles/1/..."), так что
каталог <out>/maps/<map>/ можно передавать загрузчику ассетов как есть.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "wall-portal-bluemap-fetch/1.0"
DEFAULT_URL = "http://172.105.83.163:8100"
DEFAULT_OUT = "~/.wall-portal/bluemap-cache"


# ---------------------------------------------------------------------------
# pathFromCoords (BlueMap 5.7)
# ---------------------------------------------------------------------------

def coord_part(n: int) -> str:
    """Одно число: знак перед первой цифрой, каждая цифра через '/' и хвостовой '/'.

    -1 -> "-1/", 2 -> "2/", 12 -> "1/2/".
    """
    sign = "-" if n < 0 else ""
    return sign + "/".join(str(abs(n))) + "/"


def path_from_coords(tx: int, tz: int) -> str:
    """(-1, 2) -> "x-1/z2", (12, 2) -> "x1/2/z2", (-12, -34) -> "x-1/2/z-3/4"."""
    return ("x" + coord_part(tx) + "z" + coord_part(tz)).rstrip("/")


def coords_from_path(encoded: str) -> "tuple[int, int]":
    """Обратное к path_from_coords: "x-1/2/z-3/4" -> (-12, -34)."""
    if not encoded.startswith("x") or "z" not in encoded:
        raise ValueError("not a BlueMap tile path: %r" % (encoded,))
    left, right = encoded[1:].split("z", 1)
    tx = int(left.replace("/", ""))
    tz = int(right.replace("/", ""))
    return tx, tz


def tile_coord(block: float, tile_size: float, translate: float = 0.0) -> int:
    """Индекс тайла по координате в блоках."""
    return math.floor((block - translate) / tile_size)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class NotFound(Exception):
    """404 - тайл пустой/не сгенерирован (не фатально)."""


class FetchFailed(Exception):
    """Сетевая ошибка после всех попыток."""


def fetch_bytes(url: str, timeout: float, retries: int) -> bytes:
    """GET с ретраями. 404 -> NotFound, остальное после ретраев -> FetchFailed."""
    attempts = max(1, retries + 1)
    last: FetchFailed = FetchFailed("no attempt made: " + url)
    for attempt in range(attempts):
        if attempt:
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NotFound(url) from None
            if 400 <= e.code < 500:
                raise FetchFailed("HTTP %d: %s" % (e.code, url)) from None
            last = FetchFailed("HTTP %d: %s" % (e.code, url))
        except OSError as e:  # URLError, timeout, connection reset, ...
            last = FetchFailed("%s: %s (%s)" % (type(e).__name__, e, url))
    raise last


def download(url: str, dest: Path, timeout: float, retries: int) -> "tuple[str, int]":
    """Скачать url в dest. Возвращает (status, bytes): ok/skip/missing/error."""
    if dest.exists() and dest.stat().st_size > 0:
        return "skip", dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = fetch_bytes(url, timeout, retries)
    except NotFound:
        return "missing", 0
    except FetchFailed as e:
        print("  ! %s" % (e,), file=sys.stderr)
        return "error", 0
    if not data:
        # BlueMap может отдать 200 с пустым телом для пустого тайла.
        return "missing", 0
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return "ok", len(data)


# ---------------------------------------------------------------------------
# manifest.json (формат assets/bluemap/manifest.json)
# ---------------------------------------------------------------------------

def write_manifest(map_dir: Path, origin, yaw: float, pitch: float) -> "tuple[Path, int, int]":
    tiles = []
    tiles0 = map_dir / "tiles" / "0"
    if tiles0.is_dir():
        for p in sorted(tiles0.rglob("*.prbm")):
            rel = p.relative_to(tiles0).as_posix()
            tx, tz = coords_from_path(rel[: -len(".prbm")])
            tiles.append({"tx": tx, "tz": tz, "file": "0/" + rel})

    lowres = []
    tiles1 = map_dir / "tiles" / "1"
    if tiles1.is_dir():
        # Каталог lowres/ должен существовать: путь "<map>/lowres/../tiles/1/..."
        # резолвится ОС по компонентам, и без lowres/ получим ENOENT.
        (map_dir / "lowres").mkdir(parents=True, exist_ok=True)
        for p in sorted(tiles1.rglob("*.png")):
            rel = p.relative_to(tiles1).as_posix()
            tx, tz = coords_from_path(rel[: -len(".png")])
            lowres.append({"tx": tx, "tz": tz, "file": "../tiles/1/" + rel})

    manifest = {
        "origin": [origin[0], origin[1], origin[2]],
        "yawDeg": yaw,
        "pitchDeg": pitch,
        "tiles": tiles,
        "lowres": lowres,
    }
    out = map_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out, len(tiles), len(lowres)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

STATUS_LABEL = {"ok": "ok", "skip": "skip", "missing": "404", "error": "ERR"}


def report(label: str, status: str, n: int) -> None:
    extra = "%10d B" % n if status in ("ok", "skip") else ""
    print("  %-46s %4s %s" % (label, STATUS_LABEL[status], extra), flush=True)


def parse_args(argv):
    ap = argparse.ArgumentParser(
        description="Скачивание тайлов BlueMap-сервера в локальный кэш.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--url", default=DEFAULT_URL, help="базовый URL BlueMap-сервера")
    ap.add_argument("--map", default="world", help="имя карты (см. --list-maps)")
    ap.add_argument("--x", type=float, help="координата X точки в блоках")
    ap.add_argument("--z", type=float, help="координата Z точки в блоках")
    ap.add_argument("--y", type=float, default=64.0, help="Y для origin в manifest.json")
    ap.add_argument("--radius", type=int, default=1, help="радиус hires-тайлов (в тайлах)")
    ap.add_argument("--lod", type=int, default=1, help="радиус LOD1-тайлов; <0 отключает LOD1")
    ap.add_argument("--out", default=DEFAULT_OUT, help="каталог кэша")
    ap.add_argument("--list-maps", action="store_true", help="напечатать список карт сервера и выйти")
    ap.add_argument("--no-textures", action="store_true", help="не скачивать textures.json")
    ap.add_argument("--manifest", action="store_true", help="сгенерировать manifest.json после скачивания")
    ap.add_argument("--yaw", type=float, default=0.0, help="yawDeg для manifest.json")
    ap.add_argument("--pitch", type=float, default=0.0, help="pitchDeg для manifest.json")
    ap.add_argument("--timeout", type=float, default=30.0, help="таймаут запроса, с")
    ap.add_argument("--retries", type=int, default=2, help="повторы при сетевых ошибках (всего попыток = retries+1)")
    ap.add_argument("--selftest", action="store_true", help="проверить pathFromCoords и координаты тайлов")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.selftest:
        selftest()
        print("selftest: OK")
        return 0

    base = args.url.rstrip("/")
    out = Path(os.path.expanduser(args.out))
    stats = {"ok": 0, "skip": 0, "missing": 0, "error": 0, "bytes": 0}

    def fetch(rel_url: str, rel_dest: str, label: str) -> str:
        status, n = download(base + rel_url, out / rel_dest, args.timeout, args.retries)
        stats[status] += 1
        if status == "ok":
            stats["bytes"] += n
        report(label, status, n)
        return status

    print("fetch_bluemap: %s map=%s out=%s" % (base, args.map, out), flush=True)

    # --list-maps: не пишем в кэш, только читаем/печатаем список карт.
    if args.list_maps:
        cached = out / "settings.json"
        try:
            data = cached.read_bytes() if cached.exists() else fetch_bytes(
                base + "/settings.json", args.timeout, args.retries)
        except (NotFound, FetchFailed) as e:
            print("не удалось получить settings.json: %s" % (e,), file=sys.stderr)
            return 1
        maps = json.loads(data).get("maps") or []
        if not maps:
            print("нет списка карт (settings.json пуст?)", file=sys.stderr)
            return 1
        print("Карты (%d):" % len(maps))
        for name in maps:
            print("  " + name)
        return 0

    # 1. Корневой settings.json (список карт).
    root_status = fetch("/settings.json", "settings.json", "settings.json")
    if root_status not in ("ok", "skip"):
        print("не удалось получить /settings.json", file=sys.stderr)
        return 1

    if args.x is None or args.z is None:
        print("нужны --x и --z (или --list-maps/--selftest)", file=sys.stderr)
        return 2

    # 2. settings.json карты (формат тайлов).
    map_rel = "maps/%s" % args.map
    map_settings_path = out / map_rel / "settings.json"
    map_status = fetch("/%s/settings.json" % map_rel, "%s/settings.json" % map_rel,
                       "%s/settings.json" % map_rel)
    if map_status not in ("ok", "skip") or not map_settings_path.exists():
        print("не удалось получить settings.json карты %r" % (args.map,), file=sys.stderr)
        return 1
    map_settings = json.loads(map_settings_path.read_text())

    # 3. textures.json - один раз в кэш.
    if not args.no_textures:
        fetch("/%s/textures.json" % map_rel, "%s/textures.json" % map_rel,
              "%s/textures.json" % map_rel)

    hs = map_settings.get("hires", {}) or {}
    tile_size = hs.get("tileSize", [32, 32])
    translate = hs.get("translate", [0, 0])
    cx = tile_coord(args.x, tile_size[0], translate[0])
    cz = tile_coord(args.z, tile_size[1], translate[1])
    r = max(0, args.radius)
    total = (2 * r + 1) ** 2
    i = 0
    print("hires: центр тайла (%d,%d), радиус %d -> %d тайлов" % (cx, cz, r, total))
    for tz in range(cz - r, cz + r + 1):
        for tx in range(cx - r, cx + r + 1):
            i += 1
            enc = path_from_coords(tx, tz)
            rel = "%s/tiles/0/%s.prbm" % (map_rel, enc)
            status = fetch("/" + rel, rel, "[%d/%d] tiles/0/%s.prbm" % (i, total, enc))
            if status == "ok":
                with open(out / rel, "rb") as fh:
                    head = fh.read(1)
                if head != b"\x01":
                    print("  ! %s: неизвестная версия PRBM %r" % (rel, head), file=sys.stderr)

    # 4. LOD1 PNG.
    if args.lod >= 0:
        lowres = map_settings.get("lowres", {}) or {}
        lod_size = float(lowres.get("tileSize", [500, 500])[0])
        lx = math.floor(args.x / lod_size)
        lz = math.floor(args.z / lod_size)
        lr = args.lod
        ltotal = (2 * lr + 1) ** 2
        j = 0
        print("lod1: центр тайла (%d,%d), размер %g блоков, радиус %d -> %d тайлов"
              % (lx, lz, lod_size, lr, ltotal))
        for tz in range(lz - lr, lz + lr + 1):
            for tx in range(lx - lr, lx + lr + 1):
                j += 1
                enc = path_from_coords(tx, tz)
                rel = "%s/tiles/1/%s.png" % (map_rel, enc)
                fetch("/" + rel, rel, "[%d/%d] tiles/1/%s.png" % (j, ltotal, enc))

    # 5. manifest.json для чтения кэша как локальных ассетов.
    if args.manifest:
        path, n_tiles, n_lowres = write_manifest(
            out / map_rel, (args.x, args.y, args.z), args.yaw, args.pitch
        )
        print("manifest: %s (tiles=%d, lowres=%d)" % (path, n_tiles, n_lowres))

    mib = stats["bytes"] / (1024.0 * 1024.0)
    print("Итог: скачано %d файлов (%.1f MiB), пропущено %d, пустых (404) %d, ошибок %d"
          % (stats["ok"], mib, stats["skip"], stats["missing"], stats["error"]))
    return 1 if stats["error"] else 0


# ---------------------------------------------------------------------------
# самопроверка
# ---------------------------------------------------------------------------

def selftest() -> None:
    assert coord_part(-1) == "-1/"
    assert coord_part(2) == "2/"
    assert coord_part(12) == "1/2/"
    assert coord_part(0) == "0/"

    assert path_from_coords(-1, 2) == "x-1/z2"
    assert path_from_coords(12, 2) == "x1/2/z2"
    assert path_from_coords(-12, -34) == "x-1/2/z-3/4"
    assert path_from_coords(0, 0) == "x0/z0"
    assert path_from_coords(123, -456) == "x1/2/3/z-4/5/6"

    for tx in (-1234, -12, -1, 0, 1, 2, 12, 1234):
        for tz in (-987, -34, -1, 0, 1, 2, 42):
            assert coords_from_path(path_from_coords(tx, tz)) == (tx, tz)

    # hires: tileSize 32, translate 2 (как у world)
    assert tile_coord(-23, 32, 2) == -1
    assert tile_coord(92, 32, 2) == 2
    # LOD1: 500 блоков на тайл
    assert tile_coord(-23, 500) == -1
    assert tile_coord(92, 500) == 0
    assert tile_coord(499.9, 500) == 0
    assert tile_coord(500, 500) == 1


if __name__ == "__main__":
    sys.exit(main())
