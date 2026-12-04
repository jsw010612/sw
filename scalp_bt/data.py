"""데이터: 야후 파이낸스 1시간봉(최근 약 2년) + 일봉.

받을 때마다 scalp_bt/data_store/ 에 합쳐 저장 → 2년이 지나도 과거 데이터가 계속 쌓임.
가격은 수정주가가 아닌 원래 가격(auto_adjust=False)으로 저장해서 이어 붙여도 어긋나지 않게 함.
코스피(.KS) 없으면 코스닥(.KQ) 자동 시도.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

STORE = Path(__file__).parent / "data_store"
TZ = "Asia/Seoul"
COLS = ["open", "high", "low", "close", "volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.rename(columns=str.lower)
    df = df[[c for c in COLS if c in df.columns]].copy()
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(TZ)
    df = df[(df["close"] > 0) & df["close"].notna()]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _download(sym: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.Ticker(sym).history(period=period, interval=interval, auto_adjust=False, actions=False)
            return _clean(df)
        except Exception as e:
            print(f"  {sym} {interval} 재시도 {attempt + 1}: {e}")
            time.sleep(3 * (attempt + 1))
    return pd.DataFrame(columns=COLS)


def _read_store(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df[COLS]


def _write_store(path: Path, df: pd.DataFrame):
    STORE.mkdir(exist_ok=True)
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%dT%H:%M:%S%z")
    out[["open", "high", "low", "close"]] = out[["open", "high", "low", "close"]].round(2)
    out["volume"] = out["volume"].fillna(0).astype("int64")
    out.to_csv(path)


def _merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if old.empty:
        return new
    if new.empty:
        return old
    df = pd.concat([old, new])
    return df[~df.index.duplicated(keep="last")].sort_index()   # 겹치는 봉은 새로 받은 값 우선


def load(code: str, download: bool = True, sym_hint: str | None = None):
    """반환: (1시간봉, 일봉, 심볼) 또는 (None, None, None)."""
    f1, fd, fs = STORE / f"{code}_1h.csv", STORE / f"{code}_1d.csv", STORE / f"{code}.sym"
    h_old, d_old = _read_store(f1), _read_store(fd)
    sym = fs.read_text().strip() if fs.exists() else sym_hint
    if download:
        tries = [sym] if sym else [code + ".KS", code + ".KQ"]
        for s in tries:
            h1 = _download(s, "730d", "60m")
            if len(h1) < 300 and not sym:
                continue
            d1 = _download(s, "5y", "1d")
            if len(h1):
                h1 = h1[(h1.index.hour >= 9) & (h1.index.hour <= 15)]
                h1.index = h1.index.floor("h")
                h1 = h1[~h1.index.duplicated(keep="last")]
            h_old, d_old, sym = _merge(h_old, h1), _merge(d_old, d1), s
            break
    if len(h_old) < 300 or len(d_old) < 150:
        return None, None, None
    _write_store(f1, h_old)
    _write_store(fd, d_old)
    fs.write_text(sym or code)
    return h_old, d_old, sym


INDEX_SYM = {"KS": "^KS11", "KQ": "^KQ11"}   # 코스피, 코스닥 지수


def load_index(market: str, download: bool = True) -> pd.DataFrame:
    """지수 일봉 (data_store/IDX_KS_1d.csv 등에 누적)."""
    f = STORE / f"IDX_{market}_1d.csv"
    old = _read_store(f)
    if download:
        old = _merge(old, _download(INDEX_SYM[market], "10y", "1d"))
    if len(old):
        _write_store(f, old)
    return old


def market_of(sym: str | None) -> str:
    return "KQ" if sym and sym.endswith(".KQ") else "KS"


def read_universe(path):
    """'scanner:N' → 스캐너가 저장한 state/universe.json 의 앞에서 N개(시총 큰 순, ETF·스팩 제외)
    그 외 → 텍스트 파일 (코드 이름)"""
    p = str(path)
    if p.startswith("scanner:"):
        import json
        n = int(p.split(":")[1])
        uj = Path(__file__).resolve().parent.parent / "state" / "universe.json"
        if not uj.exists():
            print("state/universe.json 없음 → universe.txt 사용")
            return [(c, nm, None) for c, nm in _read_txt(Path(__file__).parent / "universe.txt")]
        items = json.loads(uj.read_text(encoding="utf-8"))
        out = [(it["c"], it.get("n", it["c"]), it["c"] + "." + it.get("m", "KS")) for it in items[:n]]
        extra = Path(__file__).parent / "universe.txt"      # universe.txt 종목도 항상 포함
        if extra.exists():
            have = {c for c, *_ in out}
            out += [(c, nm, None) for c, nm in _read_txt(extra) if c not in have]
        return out
    return [(c, nm, None) for c, nm in _read_txt(path)]


def _read_txt(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        out.append((parts[0], parts[1] if len(parts) > 1 else parts[0]))
    return out
