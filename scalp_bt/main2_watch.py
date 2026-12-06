"""메인2 감시목록 — 평일 16:40 daily 실행 뒤에 돌아서 '다음 거래일'에 지켜볼 종목과 기준값을 저장.

결과: 저장소 맨 위 state/main2_watch.json  (서버의 자동매매가 매일 아침 받아 감)
  - 일봉 조건 1~4 (전날=오늘 종가 기준): 일봉 60일선 위 · 지수 60일선 위 · 상대강도 +5%p 이상 · 20일선 +15% 이하
  - 내일 1시간봉 6개 자리의 일목 선행A·선행B (26봉 앞당겨 그리는 값이라 오늘까지 데이터로 이미 정해짐)
  - 직전 1시간봉 25개의 고가·거래량 (20봉 최고가·평균 거래량 계산용)
  - 일봉 60일선 (익절 목표, 보유 종목용으로 전 종목 저장)

규칙은 engine.py 의 build() 와 같아야 함 → `python main2_watch.py --verify` 로 과거 날짜마다 대조
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine as E

ROOT = Path(__file__).parent
OUT = ROOT.parent / "state" / "main2_watch.json"
MAIN2_KEY = next((k for k in json.loads((ROOT / "candidates.json").read_text(encoding="utf-8")) if "메인2" in k), None)
CFG = dict(E.DEFAULT, **json.loads((ROOT / "candidates.json").read_text(encoding="utf-8"))[MAIN2_KEY])
HIST = 25          # 직전 봉 몇 개를 넘길지 (20봉 계산 + 여유)
BARS_PER_DAY = 6   # 09~14시


def _d(ix):
    return np.array([t.date() for t in ix])


def stock_record(h1: pd.DataFrame, d1: pd.DataFrame, idx_d: pd.DataFrame | None, day: date) -> dict | None:
    """day(지켜볼 날) 직전까지의 데이터만으로 기준값 계산."""
    h = h1[_d(h1.index) < day]
    d = d1[_d(d1.index) < day]
    if len(h) < 80 or len(d) < 61:
        return None
    dc = d["close"].astype(float)
    ma60 = E.sma(dc, 60).iloc[-1]
    ma20 = E.sma(dc, 20).iloc[-1]
    d_close = float(dc.iloc[-1])
    d_ext = (d_close / ma20 - 1) * 100 if ma20 == ma20 else np.nan
    dret = dc.iloc[-1] / dc.iloc[-21] - 1 if len(dc) > 20 else np.nan
    m_close = m_ma60 = np.nan
    iret = 0.0
    if idx_d is not None and len(idx_d):
        ix = idx_d[_d(idx_d.index) < day]
        if len(ix) > 60:
            ic = ix["close"].astype(float)
            m_close, m_ma60 = float(ic.iloc[-1]), float(E.sma(ic, 60).iloc[-1])
        if len(ix) > 25:
            ic2 = ix["close"].astype(float)
            ir = ic2 / ic2.shift(20) - 1
            ir.index = pd.to_datetime(_d(ir.index))
            ir = ir[~ir.index.duplicated(keep="last")]
            iret = ir.reindex(pd.to_datetime([d.index[-1].date()]), method="ffill").iloc[0]
    rs20 = (dret - iret) * 100 if dret == dret and iret == iret else np.nan

    c_htf = bool(d_close > ma60) if ma60 == ma60 else False
    c_mkt = True if m_ma60 != m_ma60 else bool(m_close > m_ma60)
    c_rs = bool(rs20 >= CFG["rs_min"]) if rs20 == rs20 else False
    c_ext = True if d_ext != d_ext else bool(d_ext <= CFG["d_ext_max"])

    _, _, a_raw, b_raw = E.ichimoku(h["high"].astype(float), h["low"].astype(float))
    a_raw, b_raw = a_raw.values, b_raw.values
    N = len(h)
    cloud = []
    for k in range(BARS_PER_DAY):
        j = N + k - (E.DISP - 1)
        if 0 <= j < N and a_raw[j] == a_raw[j] and b_raw[j] == b_raw[j]:
            cloud.append([round(float(a_raw[j]), 2), round(float(b_raw[j]), 2)])
        else:
            cloud.append([None, None])
    tail = h.tail(HIST)
    tv = d.tail(60)
    return dict(
        daily_ok=bool(c_htf and c_mkt and c_rs and c_ext),
        why={"일봉60선위": c_htf, "지수60선위": c_mkt, "상대강도": c_rs, "과열아님": c_ext},
        d_close=d_close, d60=round(float(ma60), 2) if ma60 == ma60 else None,
        rs20=round(float(rs20), 2) if rs20 == rs20 else None, d_ext=round(float(d_ext), 2) if d_ext == d_ext else None,
        cloud=cloud, hist_h=[float(x) for x in tail["high"]], hist_v=[float(x) for x in tail["volume"]],
        n_hist=N, last_bar=str(h.index[-1]), value=float((tv["close"] * tv["volume"]).median()),
    )


def _next_weekday(d: date) -> date:
    n = d + timedelta(days=1)
    while n.weekday() >= 5:
        n += timedelta(days=1)
    return n


def next_trading_day(last: date, now: datetime | None = None) -> date:
    """감시목록을 쓸 날 = 데이터 마지막 날 다음 평일. 다만 그날이 이미 지났거나(평일 공휴일에 실행된 경우)
    오늘인데 장이 끝난 시각이면 그다음 평일로 넘김. (그래도 휴일이면 다음 실행 때 다시 넘어감 —
    서버는 '직전 거래일까지의 데이터로 만든 목록인지'를 따로 확인함)"""
    now = now or datetime.now(timezone(timedelta(hours=9)))
    today = now.date()
    d = _next_weekday(last)
    while d < today or (d == today and (now.hour, now.minute) >= (15, 30)):
        d = _next_weekday(d)
    return d


def load_all(universe="scanner:200", min_value=2e9, download=False):
    uni = data.read_universe(universe)
    idx = {mk: data.load_index(mk, download=download) for mk in ("KS", "KQ")}
    out = []
    for code, name, hint in uni:
        h1, d1, sym = data.load(code, download=download, sym_hint=hint)
        if h1 is None:
            continue
        tv = d1.tail(60)
        value = float((tv["close"] * tv["volume"]).median()) if len(tv) else 0.0
        mk = data.market_of(sym)
        out.append(dict(code=code, name=name, market=mk, h1=h1, d1=d1, idx=idx.get(mk), value=value,
                        tradable=value >= min_value))
    return out


def build_watch(stocks, day: date) -> dict:
    w = {"for_date": str(day), "made": datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"), "rule": MAIN2_KEY,
         "params": {k: CFG[k] for k in ("brk_n", "brk_vol", "max_stop", "time_stop", "rs_min", "d_ext_max", "skip_first")},
         "stocks": {}, "d60": {}}
    recs = []
    for s in stocks:
        rec = stock_record(s["h1"], s["d1"], s["idx"], day)
        if rec is not None:
            recs.append((s, rec))
    last = max((r["last_bar"][:10] for _, r in recs), default=None)
    stale = 0
    for s, rec in recs:
        # 1시간봉·일봉이 다른 종목보다 하루라도 늦은 종목(거래정지·데이터 누락)은 기준값이 어긋나므로 뺌
        if rec["last_bar"][:10] != last or str(_d(s["d1"].index)[-1]) != last:
            stale += 1
            continue
        if rec["d60"]:
            w["d60"][s["code"]] = rec["d60"]
        if s["tradable"] and rec["daily_ok"]:
            rec.update(name=s["name"], market=s["market"])
            w["stocks"][s["code"]] = rec
    w["data_last_day"] = last
    w["n_universe"] = len(stocks)
    w["n_stale"] = stale
    w["n_watch"] = len(w["stocks"])
    return w


def verify(stocks, days=120):
    """과거 날짜마다 '감시목록 + 그날 1시간봉'으로 판단한 신호가 engine.build() 와 같은지 대조."""
    agree = diff = sig_eng = sig_live = 0
    samples = []
    sys.path.insert(0, str(ROOT.parent / "kis_trader"))
    import main2_core as C
    for s in stocks:
        if not s["tradable"]:
            continue
        P = E.prepare(s["h1"], s["d1"], s["idx"])
        ok, *_ = E.build(P, CFG)
        ix = P["index"]
        dts = _d(ix)
        uniq = sorted(set(dts))[-days:]
        for day in uniq:
            pos = np.flatnonzero(dts == day)
            rec = stock_record(s["h1"], s["d1"], s["idx"], day)
            if rec is None:
                continue
            today = [dict(hour=int(ix[i].hour), o=P["o"][i], h=P["h"][i], l=P["l"][i], c=P["c"][i], v=P["v"][i]) for i in pos]
            for k, i in enumerate(pos):
                live = C.signal(rec, today, k)[0]
                eng = bool(ok[i])
                sig_eng += eng
                sig_live += live
                if live == eng:
                    agree += 1
                else:
                    diff += 1
                    if len(samples) < 15:
                        samples.append((s["code"], str(ix[i]), eng, live, C.signal(rec, today, k)[3]))
    print(f"대조 {agree + diff}봉 · 일치 {agree} · 불일치 {diff} · 엔진 신호 {sig_eng} · 감시목록 신호 {sig_live}")
    for x in samples:
        print("  불일치", x)
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="scanner:200")
    ap.add_argument("--min-value", type=float, default=2e9)
    ap.add_argument("--download", action="store_true", help="데이터 새로 받기 (daily 뒤에 돌리면 필요 없음)")
    ap.add_argument("--verify", type=int, default=0, help="최근 N거래일 대조 검사")
    a = ap.parse_args()
    stocks = load_all(a.universe, a.min_value, a.download)
    print(f"종목 {len(stocks)}개 (거래대금 기준 통과 {sum(s['tradable'] for s in stocks)}개)")
    if a.verify:
        sys.exit(1 if verify(stocks, a.verify) else 0)
    last = max(max(_d(s["h1"].index)) for s in stocks)
    day = next_trading_day(last)
    w = build_watch(stocks, day)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(w, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"→ {OUT.relative_to(ROOT.parent)} · {day} 감시 {w['n_watch']}종목 / 전체 {w['n_universe']} · 데이터 마지막 {w['data_last_day']} · 데이터 늦은 종목 {w['n_stale']}")
    for c, r in sorted(w["stocks"].items(), key=lambda x: -x[1]["value"])[:15]:
        print(f"   {c} {r['name']} 상대강도 {r['rs20']:+.1f}%p · 20선 대비 {r['d_ext']:+.1f}% · 구름(09시) {r['cloud'][0]}")


if __name__ == "__main__":
    main()
