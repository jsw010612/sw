"""1시간봉 구름 지지 눌림목 단타 – 지표·신호·시뮬레이션 엔진.

트레이딩뷰 파인 스크립트(1H_cloud_pullback_scalp_v1.pine)와 같은 규칙을 파이썬으로 옮긴 것.
- 판단은 1시간봉 마감 기준, 진입은 다음 봉 시가
- 장중 손절/1차익절/상위이평 목표는 지정가·스탑처럼 봉 안에서 체결
- 같은 봉에서 손절과 목표가 둘 다 닿으면 손절 먼저 (보수적으로)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 비용 (2026년 기준): 수수료 한쪽 0.015%, 매도 거래세 0.20%, 슬리피지 한쪽 0.05%
FEE = 0.00015
TAX = 0.0020
SLIP = 0.0005

RSI_LEN = 10
PPO_FAST, PPO_SLOW, PPO_SIG = 12, 26, 9
TENKAN, KIJUN, SPANB, DISP = 9, 26, 52, 26
PIV_L, PIV_R = 5, 2
MIN_GAP, MAX_GAP = 5, 60
DIV_VALID = 6
TOUCH_LB = 5
STOP_BUF = 0.5
ATR_MULT = 2.0
TP1_PCT = 4.0
SWING_LEN = 20
MIN_TGT_PCT = 3.0
OB_4H, OB_1H = 70.0, 80.0
MIN_RR = 1.0


# ───────────────────────── 기본 지표 ─────────────────────────
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return r.fillna(100).where(close.notna())


def donchian(h: pd.Series, l: pd.Series, n: int) -> pd.Series:
    return (h.rolling(n, min_periods=n).max() + l.rolling(n, min_periods=n).min()) / 2


def atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def ichimoku(h, l):
    tk = donchian(h, l, TENKAN)
    kj = donchian(h, l, KIJUN)
    a_raw = (tk + kj) / 2
    b_raw = donchian(h, l, SPANB)
    return tk, kj, a_raw, b_raw


# ───────────────────────── 피벗 · 다이버전스 ─────────────────────────
def pivots(x: np.ndarray, L: int, R: int, low: bool):
    """확인된 피벗: (피벗 봉 p, 확인 봉 p+R) 목록. TV ta.pivotlow/high 근사."""
    n = len(x)
    out = []
    for p in range(L, n - R):
        w = x[p - L:p + R + 1]
        v = x[p]
        if np.isnan(v) or np.isnan(w).any():
            continue
        if low:
            if v == w.min() and v < x[p - L:p].min():
                out.append(p)
        else:
            if v == w.max() and v > x[p - L:p].max():
                out.append(p)
    return out


def div_events(price: np.ndarray, osc_list, low: bool):
    """연속한 두 피벗 비교. 반환: dict(conf_bar -> (piv_bar, price, {name: (hidden, regular)}))."""
    piv = pivots(price, PIV_L, PIV_R, low)
    ev = {}
    prev = None
    for p in piv:
        c = p + PIV_R
        flags = {}
        if prev is not None:
            gap = p - prev
            if MIN_GAP <= gap <= MAX_GAP:
                for name, osc in osc_list:
                    if np.isnan(osc[p]) or np.isnan(osc[prev]):
                        flags[name] = (False, False)
                        continue
                    if low:
                        hid = price[p] > price[prev] and osc[p] < osc[prev]
                        reg = price[p] < price[prev] and osc[p] > osc[prev]
                    else:  # 약세: 일반 = 고점↑ 지표↓
                        reg = price[p] > price[prev] and osc[p] < osc[prev]
                        hid = price[p] < price[prev] and osc[p] > osc[prev]
                    flags[name] = (hid, reg)
        ev[c] = (p, price[p], flags)
        prev = p
    return ev


# ───────────────────────── 종목별 사전 계산 ─────────────────────────
def prepare(h1: pd.DataFrame, d1: pd.DataFrame) -> dict:
    """h1: 1시간봉 OHLCV (Asia/Seoul tz index). d1: 일봉 OHLCV."""
    h1 = h1.copy()
    o, h, l, c, v = (h1[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(h1)

    tk, kj, a_raw, b_raw = ichimoku(h, l)
    spanA = a_raw.shift(DISP - 1)
    spanB = b_raw.shift(DISP - 1)
    cloud_top = np.fmax(spanA, spanB)

    r = rsi(c, RSI_LEN)
    e_slow = ema(c, PPO_SLOW)
    ppo = (ema(c, PPO_FAST) - e_slow) / e_slow * 100
    hist = ppo - ema(ppo, PPO_SIG)

    P = dict(
        index=h1.index, n=n,
        o=o.values, h=h.values, l=l.values, c=c.values, v=v.values,
        tenkan=tk.values, kijun=kj.values, spanA=spanA.values, spanB=spanB.values,
        cloud_top=cloud_top.values,
        ma20=sma(c, 20).values, ma60=sma(c, 60).values, ma120=sma(c, 120).values,
        rsi=r.values, hist=hist.values, atr=atr(h, l, c).values,
        swing_hi=h.rolling(SWING_LEN, min_periods=SWING_LEN).max().shift(1).values,
        vol5=sma(v, 5).shift(1).values, vol20=sma(v, 20).shift(1).values,
        hour=np.array([t.hour for t in h1.index]),
    )

    # ── 일봉 (전날 완성값) ──
    d = d1.copy()
    dc = d["close"].astype(float)
    _, _, da, db = ichimoku(d["high"].astype(float), d["low"].astype(float))
    dfeat = pd.DataFrame({
        "d_close": dc,
        "d_ma20": sma(dc, 20), "d_ma60": sma(dc, 60), "d_ma120": sma(dc, 120),
        "d_cloud": np.fmax(da.shift(DISP - 1), db.shift(DISP - 1)),
    }, index=d.index).shift(1)
    dfeat.index = pd.to_datetime([t.date() for t in dfeat.index])
    dfeat = dfeat[~dfeat.index.duplicated(keep="last")].sort_index()
    keys = pd.DataFrame({"k": pd.to_datetime([t.date() for t in h1.index])})
    m = pd.merge_asof(keys, dfeat.reset_index().rename(columns={"index": "k"}), on="k", direction="backward")
    for col in dfeat.columns:
        P[col] = m[col].values

    # ── 4시간봉 (09~13시, 13~15:30) 직전 완성값 ──
    bucket = pd.Series([f"{t.date()}_{int(t.hour >= 13)}" for t in h1.index], index=h1.index)
    codes, uniq = pd.factorize(bucket)
    g = pd.DataFrame({"c": c.values, "b": codes}).groupby("b")["c"].last()
    h4c = g.astype(float)
    h4 = pd.DataFrame({
        "h4_close": h4c, "h4_ma60": sma(h4c, 60), "h4_ma120": sma(h4c, 120), "h4_rsi": rsi(h4c, RSI_LEN),
    }).shift(1)
    for col in h4.columns:
        P[col] = h4[col].values[codes]

    # ── 다이버전스 이벤트 (가격 저점/고점 기준) ──
    P["bull_ev"] = div_events(P["l"], [("rsi", P["rsi"]), ("ppo", P["hist"])], low=True)
    P["bear_ev"] = div_events(P["h"], [("rsi", P["rsi"])], low=False)
    bear = np.zeros(n, bool)
    for cb, (_, _, fl) in P["bear_ev"].items():
        if cb < n and fl.get("rsi", (False, False))[1]:
            bear[cb] = True
    P["bear_div"] = bear
    return P


# ───────────────────────── 설정 ─────────────────────────
DEFAULT = dict(
    htf="d_ma60",          # none / d_ma20 / d_ma60 / d_cloud / d_ma60+4h / d_ma20+4h
    sup="spanA",           # spanA / kijun / cloudtop
    above_n=5, bull_cloud=True, kj_flat=False, touch_pct=1.0,
    ma_conf="60or120",     # off / 60or120 / both / 60 / 120 / any3
    ma_conf_pct=1.5, ma_align=False,
    div_mode="or",         # off / rsi / ppo / or / and
    div_type="hidden",     # hidden / both
    rsi_max=50.0, rsi_turn=True, hist_up=True,
    trig="bull",           # none / bull / break
    vol_dry=False, skip_first=True, skip_last=False,
    stop="sup",            # sup / divlow / fixed / atr
    max_stop=3.0,
    tp1="swing",           # off / swing / R / pct
    tp1_r=1.5, tp1_qty=50, move_be=True,
    fin="nearest",         # off / h4_60 / h4_120 / d60 / d120 / nearest
    ex_bear=True, ex_4hob=True, ex_1hob=False,
    trail="spanA",         # off / spanA / kijun / ma20
    trail_after_tp1=True,
    time_stop=35,
)

PRESETS = {
    "① 기본 정석": dict(DEFAULT),
    "② 보수": dict(DEFAULT, htf="d_ma60+4h+cloud", above_n=8, kj_flat=True, touch_pct=0.8, ma_conf_pct=1.0,
                   ma_align=True, div_mode="and", rsi_max=45.0, trig="break", vol_dry=True,
                   stop="divlow", tp1="R", tp1_r=2.0, time_stop=0),
    "③ 빈도형": dict(DEFAULT, htf="d_ma20", above_n=3, bull_cloud=False, touch_pct=1.5, ma_conf="any3",
                    ma_conf_pct=2.0, div_mode="off", div_type="both", rsi_max=55.0, hist_up=False,
                    skip_first=False, max_stop=2.5, tp1="R", tp1_r=1.5, tp1_qty=70, fin="h4_60",
                    ex_4hob=False, ex_1hob=True, trail="kijun", time_stop=21),
    "④ 추세 강화": dict(DEFAULT, htf="d_ma20+4h", kj_flat=True, ma_align=True, rsi_max=55.0, rsi_turn=False,
                      max_stop=4.0, tp1_qty=30, fin="d120", ex_bear=False, trail="ma20", time_stop=0),
    "⑤ 기준선 지지": dict(DEFAULT, sup="kijun", kj_flat=True, div_type="both", trail="kijun"),
}

SPACE = dict(
    htf=["none", "d_ma20", "d_ma60", "d_cloud", "d_ma60+4h", "d_ma20+4h"],
    sup=["spanA", "kijun", "cloudtop"],
    above_n=[3, 5, 8],
    bull_cloud=[True, False],
    kj_flat=[True, False],
    touch_pct=[0.5, 1.0, 1.5, 2.0],
    ma_conf=["off", "60or120", "both", "60", "120", "any3"],
    ma_conf_pct=[1.0, 1.5, 2.0, 3.0],
    ma_align=[True, False],
    div_mode=["off", "rsi", "ppo", "or", "and"],
    div_type=["hidden", "both"],
    rsi_max=[40.0, 45.0, 50.0, 55.0, 100.0],
    rsi_turn=[True, False],
    hist_up=[True, False],
    trig=["none", "bull", "break"],
    vol_dry=[True, False],
    skip_first=[True, False],
    stop=["sup", "divlow", "fixed", "atr"],
    max_stop=[2.0, 2.5, 3.0, 4.0, 5.0],
    tp1=["off", "swing", "R", "pct"],
    tp1_r=[1.0, 1.5, 2.0, 3.0],
    tp1_qty=[30, 50, 70, 100],
    fin=["off", "h4_60", "h4_120", "d60", "d120", "nearest"],
    ex_bear=[True, False],
    ex_4hob=[True, False],
    ex_1hob=[True, False],
    trail=["off", "spanA", "kijun", "ma20"],
    time_stop=[0, 14, 21, 35],
)


# ───────────────────────── 신호 계산 ─────────────────────────
def _nanb(x):
    return np.nan_to_num(x, nan=0.0).astype(bool)


def build(P: dict, cfg: dict):
    n = P["n"]
    c, l, h, o = P["c"], P["l"], P["h"], P["o"]
    sup = {"spanA": P["spanA"], "kijun": P["kijun"], "cloudtop": P["cloud_top"]}[cfg["sup"]]

    with np.errstate(invalid="ignore"):
        # 상위 프레임
        ok = np.ones(n, bool)
        htf = cfg["htf"]
        if "d_ma20" in htf:
            ok &= P["d_close"] > P["d_ma20"]
        if "d_ma60" in htf:
            ok &= P["d_close"] > P["d_ma60"]
        if "cloud" in htf:
            ok &= P["d_close"] > P["d_cloud"]
        if "4h" in htf:
            ok &= P["h4_close"] > P["h4_ma60"]

        # 구름 안착
        above = pd.Series((c > P["cloud_top"]).astype(int)).rolling(cfg["above_n"] + TOUCH_LB, min_periods=1).sum().values
        ok &= above >= cfg["above_n"]
        if cfg["bull_cloud"]:
            ok &= P["spanA"] > P["spanB"]
        if cfg["kj_flat"]:
            ok &= P["kijun"] >= np.roll(P["kijun"], 3)

        # 지지선 터치 + 종가 위
        touch = (l <= sup * (1 + cfg["touch_pct"] / 100)).astype(int)
        ok &= pd.Series(touch).rolling(TOUCH_LB + 1, min_periods=1).max().values > 0
        ok &= c > sup

        # 이평선 겹침
        def near(m):
            return np.abs(m - sup) / sup * 100 <= cfg["ma_conf_pct"]
        mc = cfg["ma_conf"]
        if mc != "off":
            conf = {
                "60or120": near(P["ma60"]) | near(P["ma120"]),
                "both": near(P["ma60"]) & near(P["ma120"]),
                "60": near(P["ma60"]), "120": near(P["ma120"]),
                "any3": near(P["ma20"]) | near(P["ma60"]) | near(P["ma120"]),
            }[mc]
            ok &= conf
        if cfg["ma_align"]:
            ok &= (P["ma20"] > P["ma60"]) & (P["ma60"] > P["ma120"])

        # 강세 다이버전스
        last_div = np.full(n, -10 ** 9)
        last_low = np.full(n, np.nan)
        if cfg["div_mode"] != "off":
            for cb, (pb, px, fl) in P["bull_ev"].items():
                if cb >= n or not fl:
                    continue
                def hit(name):
                    hid, reg = fl.get(name, (False, False))
                    return hid or (cfg["div_type"] == "both" and reg)
                m = cfg["div_mode"]
                d = {"rsi": hit("rsi"), "ppo": hit("ppo"), "or": hit("rsi") or hit("ppo"),
                     "and": hit("rsi") and hit("ppo")}[m]
                if not d:
                    continue
                s = sup[pb]
                if np.isnan(s) or not (px <= s * (1 + cfg["touch_pct"] / 100) and px >= s * (1 - cfg["max_stop"] / 100)):
                    continue
                last_div[cb] = cb
                last_low[cb] = px
            last_div = np.maximum.accumulate(last_div)
            last_low = pd.Series(last_low).ffill().values
            ok &= (np.arange(n) - last_div) <= DIV_VALID

        # 트리거
        r = P["rsi"]
        ok &= r <= cfg["rsi_max"]
        if cfg["rsi_turn"]:
            ok &= r > np.roll(r, 1)
        if cfg["hist_up"]:
            ok &= P["hist"] > np.roll(P["hist"], 1)
        if cfg["trig"] == "bull":
            ok &= c > o
        elif cfg["trig"] == "break":
            ok &= c > np.roll(h, 1)
        if cfg["vol_dry"]:
            ok &= P["vol5"] < P["vol20"]
        if cfg["skip_first"]:
            ok &= P["hour"] != 9
        if cfg.get("skip_last"):
            ok &= P["hour"] != 15

        # 손절 / 목표
        sup_stop = sup * (1 - STOP_BUF / 100)
        hard = c * (1 - cfg["max_stop"] / 100)
        st = cfg["stop"]
        if st == "sup":
            calc = sup_stop
        elif st == "divlow":
            calc = np.where(np.isnan(last_low), sup_stop, last_low * (1 - STOP_BUF / 100))
        elif st == "fixed":
            calc = hard
        else:
            calc = c - P["atr"] * ATR_MULT
        risk_stop = np.fmax(calc, hard)
        risk = c - risk_stop
        ok &= risk > c * 0.003

        t = cfg["tp1"]
        if t == "swing":
            tp1 = np.where(P["swing_hi"] > c * 1.005, P["swing_hi"], c + risk * cfg["tp1_r"])
        elif t == "R":
            tp1 = c + risk * cfg["tp1_r"]
        elif t == "pct":
            tp1 = c * (1 + TP1_PCT / 100)
        else:
            tp1 = np.full(n, np.nan)
        if t != "off":
            ok &= (tp1 - c) / risk >= MIN_RR

        ent_stop = hard if st == "sup" else risk_stop

    ok[:150] = False  # 지표 워밍업
    ok = _nanb(ok)
    return ok, ent_stop, tp1, sup


def simulate(P: dict, cfg: dict, start_i: int = 0, end_i: int | None = None):
    sig, ent_stop, tp1_arr, sup = build(P, cfg)
    n = P["n"]
    end_i = n if end_i is None else end_i
    o, h, l, c = P["o"], P["h"], P["l"], P["c"]
    idx = np.flatnonzero(sig[start_i:end_i]) + start_i
    trail_line = {"spanA": P["spanA"], "kijun": P["kijun"], "ma20": P["ma20"]}.get(cfg["trail"])
    sup_stop_line = sup * (1 - STOP_BUF / 100)
    fin_map = {"h4_60": [P["h4_ma60"]], "h4_120": [P["h4_ma120"]], "d60": [P["d_ma60"]], "d120": [P["d_ma120"]],
               "nearest": [P["h4_ma60"], P["h4_ma120"], P["d_ma60"], P["d_ma120"]]}.get(cfg["fin"], [])
    trades = []
    free_from = 0
    buy_cost = 1 + FEE
    sell_keep = 1 - FEE - TAX
    for s in idx:
        if s < free_from:
            continue
        e = s + 1
        if e >= end_i:
            break
        entry = o[e] * (1 + SLIP)
        stop = ent_stop[s]
        tp1 = tp1_arr[s]
        has_tp1 = cfg["tp1"] != "off" and not np.isnan(tp1)
        rem = 1.0
        pnl = 0.0
        tp1_done = False
        pending = None
        reason = "보유중"
        j = e
        exit_j = end_i - 1

        def sell(px, q):
            return q * (px * (1 - SLIP) * sell_keep / (entry * buy_cost) - 1)

        while j < end_i:
            if pending:
                pnl += sell(o[j], rem)
                rem = 0
                reason = pending
                exit_j = j
                break
            stop_use = max(stop, entry * 1.002) if (tp1_done and cfg["move_be"]) else stop
            # 손절 (갭 하락이면 시가)
            if l[j] <= stop_use:
                px = min(o[j], stop_use)
                pnl += sell(px, rem)
                rem = 0
                reason = "본절/잔량손절" if tp1_done else "손절"
                exit_j = j
                break
            # 1차 익절
            if has_tp1 and not tp1_done and h[j] >= tp1:
                q = min(rem, cfg["tp1_qty"] / 100)
                pnl += sell(max(o[j], tp1), q)
                rem -= q
                tp1_done = True
                if rem <= 1e-9:
                    reason = "1차익절(전량)"
                    exit_j = j
                    break
            # 상위 이평 목표
            if fin_map:
                cands = [m[j] for m in fin_map if not np.isnan(m[j]) and m[j] > entry * (1 + MIN_TGT_PCT / 100)]
                if cands:
                    tg = min(cands)
                    if h[j] >= tg:
                        pnl += sell(max(o[j], tg), rem)
                        rem = 0
                        reason = "상위이평 도달"
                        exit_j = j
                        break
            # 종가 기준 청산 → 다음 봉 시가
            in_profit = c[j] > entry
            if cfg["stop"] == "sup" and c[j] < sup_stop_line[j]:
                pending = "지지선 이탈"
            elif trail_line is not None and (tp1_done or not cfg["trail_after_tp1"]) and c[j] < trail_line[j]:
                pending = "추적청산"
            elif cfg["ex_bear"] and P["bear_div"][j] and in_profit:
                pending = "약세다이버"
            elif cfg["ex_4hob"] and P["h4_rsi"][j] >= OB_4H and in_profit:
                pending = "4H 과매수"
            elif cfg["ex_1hob"] and P["rsi"][j] >= OB_1H and in_profit:
                pending = "1H 과매수"
            elif cfg["time_stop"] > 0 and j - s >= cfg["time_stop"] and c[j] < entry * 1.005:
                pending = "시간손절"
            j += 1
        if rem > 0 and reason == "보유중":
            pnl += sell(c[end_i - 1], rem)
        trades.append((P["index"][e], P["index"][exit_j], pnl, exit_j - e + 1, reason))
        free_from = exit_j
    return trades


# ───────────────────────── 성과 지표 ─────────────────────────
def stats(trades, size=0.30):
    if not trades:
        return dict(n=0, win=0.0, avg=0.0, pf=0.0, total=0.0, mdd=0.0, hold=0.0, score=-99.0)
    tr = sorted(trades, key=lambda t: t[1])
    r = np.array([t[2] for t in tr])
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumprod(1 + r * size)
    peak = np.maximum.accumulate(eq)
    mdd = ((eq - peak) / peak).min()
    sd = r.std(ddof=1) if len(r) > 1 else 0
    score = (r.mean() / sd * np.sqrt(len(r))) if sd > 0 else 0.0
    return dict(
        n=len(r), win=float((r > 0).mean() * 100), avg=float(r.mean() * 100),
        pf=float(pos / neg) if neg > 0 else float("inf") if pos > 0 else 0.0,
        total=float((eq[-1] - 1) * 100), mdd=float(mdd * 100),
        hold=float(np.mean([t[3] for t in tr])), score=float(score),
    )
