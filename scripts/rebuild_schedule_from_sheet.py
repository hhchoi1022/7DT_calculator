"""
Rebuild schedule.json of the Scheduling page from an exported observation list (the Google Sheet written by
"Write to Google Sheet", e.g. worksheet Open_2612) and the Phase-2 request files.

Each sheet row is one scheduled part: program_id, objname, starttime, endtime, count, target_count,
cadence, note. Rows are matched to the parsed request targets of the same programme by their name
(letters and digits only, case-insensitive); when several target sets share a name (OMC2/3 #1 ... #4)
a row goes to the set whose requested OBS_WINDOW contains its start (the one with fewer rows so far if
several do), else to the set with the fewest rows in file order.
Target sets without a sheet row are written with their default settings and scheduled = off.

    python scripts/rebuild_schedule_from_sheet.py SHEET.json REQUEST_FOLDER [--write]

SHEET.json: {"header": [...], "rows": [{column: value}, ...]} (or a plain list of row dicts).
Without --write the result is only reported; with it, REQUEST_FOLDER/schedule.json is written
(an existing file is kept as backup/schedule_<time>.json first).
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sevendt_calc import phase2, trigger          # noqa: E402


def _norm(name: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(name).lower())


def _value(text, default=''):
    text = '' if text is None else str(text).strip()
    return default if text in ('', 'None', 'none', 'nan') else text


def rebuild(sheet_rows: list, requests: list, tables: dict | None = None) -> tuple[dict, list]:
    """(target key -> [TargetSettings], report lines)."""
    report = []
    settings = {}
    by_pid = {}
    for row in sheet_rows:
        by_pid.setdefault(_value(row.get('program_id')), []).append(row)
    for req in requests:
        rows = by_pid.pop(req.project_id or req.key, [])
        groups = {}
        for j, t in enumerate(req.targets):
            groups.setdefault(_norm(t.label), []).append(j)
        assigned = {j: [] for j in range(len(req.targets))}
        for row in rows:
            name = _norm(row.get('objname'))
            js = groups.get(name)
            if not js:
                report.append(f'{req.key}: sheet row "{row.get("objname")}" matches no target of the request file')
                continue
            start = _value(row.get('starttime')).split(',')[0].strip()
            if len(js) == 1:
                pick = js[0]
            else:                                   # same name: the set whose OBS_WINDOW holds the start, the emptier one first; else file order
                inside = [j for j in js if inside_any(req.targets[j], start)]
                pool = inside or js
                pick = min(pool, key=lambda j: (len(assigned[j]), js.index(j)))
            assigned[pick].append(row)
        for j, t in enumerate(req.targets):
            key = phase2.target_key(req, t)
            parts = []
            for row in assigned[j]:
                parts.append(phase2.TargetSettings(start=_value(row.get('starttime')), end=_value(row.get('endtime')), count=int(float(_value(row.get('count'), '1'))),
                                                   epochs=int(float(_value(row.get('target_count'), '1'))), cadence=int(float(_value(row.get('cadence'), '0'))),
                                                   note=_value(row.get('note')), enabled=True))
            if not parts:
                table = (tables or {}).get(req.key)
                default = phase2.default_target_settings(req, t, table, j) if table is not None else phase2.TargetSettings(
                    start=phase2.PROGRAM_START, end=phase2.PROGRAM_END, count=int(t.nframes or 1), epochs=1)
                default.enabled = False
                parts = [default]
                report.append(f'{key}: not in the sheet -> default settings, scheduled = off')
            settings[key] = parts
    for pid, rows in by_pid.items():
        report.append(f'programme {pid}: {len(rows)} sheet rows without a request file')
    return settings, report


def inside_any(t, start: str) -> bool:
    if not start:
        return False
    d0 = phase2.as_datetime(start).date()
    return any(w.first_date <= d0 <= w.last_date for w in t.windows)


def main(argv: list) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 1
    raw = json.loads(Path(argv[1]).read_text())
    rows = raw['rows'] if isinstance(raw, dict) else raw
    folder = Path(argv[2])
    requests = phase2.load_requests(folder, trigger.load_projects())
    tables = None
    try:
        from sevendt_calc import visibility as vis
        grid = vis.season_grid(phase2.PROGRAM_START, n_nights=phase2.PROGRAM_NIGHTS)
        moon = vis.moon_illumination_nights(grid)
        tables = {r.key: phase2.night_table(r, grid, moon) for r in requests}
    except Exception as exc:                                  # defaults without visibility are good enough for disabled rows
        print('note: no night tables (', exc, ')')
    settings, report = rebuild(rows, requests, tables)
    n_parts = sum(len(v) for v in settings.values())
    n_on = sum(1 for v in settings.values() for p in v if p.enabled)
    print(f'{len(rows)} sheet rows -> {len(settings)} target sets, {n_parts} parts, {n_on} scheduled')
    for line in report:
        print('  ', line)
    if '--write' in argv:
        path = phase2.save_schedule(folder, settings)
        print('written', path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
