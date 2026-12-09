"""Measure completed sector swings with symmetric directional-change thresholds."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = PROJECT_ROOT
DATA = ROOT / "data/industry/extension_index"
OUT = ROOT / "research/results/research_sector_swing_results"
SECTORS = {
    "000928.SH": "能源", "399929.SZ": "材料", "399930.SZ": "工业",
    "399931.SZ": "可选消费", "000932.SH": "主要消费", "000933.SH": "医药卫生",
    "000934.SH": "金融地产", "000935.SH": "信息技术",
    "399936.SZ": "电信业务", "399937.SZ": "公用事业",
}
MODERN = [code for code in SECTORS if code.endswith(".SH")]


def swings(close, threshold):
    values = np.log(close.to_numpy())
    level = np.log1p(threshold)
    low = high = 0
    direction = 0
    pivots = []
    for i, value in enumerate(values[1:], 1):
        if direction >= 0 and value >= values[high]:
            high = i
        if direction <= 0 and value <= values[low]:
            low = i
        if direction == 0:
            if value - values[low] >= level:
                pivots.append((low, i))
                direction, high = 1, i
            elif values[high] - value >= level:
                pivots.append((high, i))
                direction, low = -1, i
        elif direction == 1 and values[high] - value >= level:
            pivots.append((high, i))
            direction, low = -1, i
        elif direction == -1 and value - values[low] >= level:
            pivots.append((low, i))
            direction, high = 1, i
    # The first swing may have started before the window, and the last unconfirmed swing is open.
    for (start, first_confirm), (end, confirm) in zip(pivots[1:], pivots[2:]):
        yield dict(start=close.index[start], end=close.index[end],
                   start_confirmed=close.index[first_confirm], end_confirmed=close.index[confirm],
                   direction="up" if values[end] > values[start] else "down",
                   sessions=end-start, calendar_days=(close.index[end]-close.index[start]).days,
                   move=np.expm1(values[end]-values[start]))


def main():
    data = {}
    for code in SECTORS:
        frames = [pd.read_parquet(path) for path in sorted(DATA.glob(f"{code}_*.parquet"))]
        raw = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
        close = pd.Series(pd.to_numeric(raw.close).to_numpy(), index=pd.to_datetime(raw.trade_date), name=code)
        assert close.index.is_unique and close.gt(0).all()
        data[code] = close.sort_index()
    rows = []
    for sample, start, end, codes in [
        ("early", "2009-07-03", "2016-05-31", list(SECTORS)),
        ("recent", "2016-06-01", "2026-11-06", MODERN),
    ]:
        common = pd.concat([data[code] for code in codes], axis=1).loc[start:end]
        if common.isna().any().any():
            raise ValueError(f"Missing sector quotes in {sample}: {common.isna().sum().to_dict()}")
        print(sample, common.index.min().date(), common.index.max().date(), len(common))
        for code in codes:
            for threshold in (.20, .30, .40):
                rows.extend(dict(sample=sample, code=code, sector=SECTORS[code], threshold=threshold, **row)
                            for row in swings(common[code], threshold))
    events = pd.DataFrame(rows)
    summary = events.groupby(["sample", "threshold", "direction"]).sessions.agg(
        count="size", median="median", q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
    sector = events[events.threshold.eq(.30)].groupby(["sample", "sector", "direction"]).sessions.agg(
        count="size", median="median")
    OUT.mkdir(exist_ok=True)
    events.to_parquet(OUT / "swings.parquet", index=False)
    summary.to_parquet(OUT / "summary.parquet")
    print(summary.to_string())
    print(sector.to_string())
    print(events.query("threshold==0.30 and sample=='recent'").groupby("direction").calendar_days.median())


if __name__ == "__main__":
    main()
