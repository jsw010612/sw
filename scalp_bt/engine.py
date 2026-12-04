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
def prepare(h1: pd.DataFrame, d1: pd.DataFrame, idx_d: pd.DataFrame | None = None) -> dict:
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

    # ── 시장 지수 (전날 완성값): 종가, 20일선, 60일선 ──
    if idx_d is not None and len(idx_d) > 60:
        ic = idx_d["close"].astype(float)
        mf = pd.DataFrame({"m_close": ic, "m_ma20": sma(ic, 20), "m_ma60": sma(ic, 60)}, index=idx_d.index).shift(1)
        mf.index = pd.to_datetime([t.date() for t in mf.index])
        mf = mf[~mf.index.duplicated(keep="last")].sort_index()
        mm = pd.merge_asof(keys, mf.reset_index().rename(columns={"index": "k"}), on="k", direction="backward")
        for col in mf.columns:
            P[col] = mm[col].values
    else:
        for col in ("m_close", "m_ma20", "m_ma60"):
            P[col] = np.full(n, np.nan)

    # ── 상대강도: 종목 20일 수익률 − 지수 20일 수익률 (전날 기준, %) / 일봉 20선 이격도 ──
    dret = dc / dc.shift(20) - 1
    if idx_d is not None and len(idx_d) > 25:
        ic2 = idx_d["close"].astype(float)
        iret = (ic2 / ic2.shift(20) - 1)
        iret.index = pd.to_datetime([t.date() for t in iret.index])
        iret = iret[~iret.index.duplicated(keep="last")]
        dkey = pd.to_datetime([t.date() for t in d.index])
        iret_d = pd.Series(iret.reindex(dkey, method="ffill").values, index=d.index)
    else:
        iret_d = pd.Series(0.0, index=d.index)
    extra = pd.DataFrame({"rs20": (dret - iret_d) * 100,
                          "d_ext": (dc / sma(dc, 20) - 1) * 100}, index=d.index).shift(1)
    extra.index = pd.to_datetime([t.date() for t in extra.index])
    extra = extra[~extra.index.duplicated(keep="last")].sort_index()
    me = pd.merge_asof(keys, extra.reset_index().rename(columns={"index": "k"}), on="k", direction="backward")
    P["rs20"], P["d_ext"] = me["rs20"].values, me["d_ext"].values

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
    cb = np.fmin(P["spanA"], P["spanB"])
    P["sweep_lines"] = {"spanB": [P["spanB"]], "cloudbot": [cb], "ma120": [P["ma120"]],
                        "any": [P["spanB"], cb, P["ma120"]]}
    return P


# ───────────────────────── 설정 ─────────────────────────
DEFAULT = dict(
    entry="touch",         # touch(터치) / reclaim(속임수 복귀) / both / breakout(1H 돌파) / random(대조군)
    htf="d_ma60",          # none / d_ma20 / d_ma60 / d_cloud / d_ma60+4h / d_ma20+4h / d_ma60+4h+cloud
    mkt="off",             # 시장 필터(지수 전날 종가): off / ma20 / ma60 / both(둘 다 위) / either(하나라도 위)
    sup="spanA",           # spanA / kijun / cloudtop
    above_n=5, bull_cloud=True, kj_flat=False, touch_pct=1.0,
    min_cloud=0.0,         # 구름 두께 최소 % ((선행A-선행B)/종가)
    ma_conf="60or120",     # off / 60or120 / both / 60 / 120 / any3
    ma_conf_pct=1.5, ma_align=False,
    div_mode="or",         # off / rsi / ppo / or / and
    div_type="hidden",     # hidden / both
    rsi_max=50.0, rsi_turn=True, hist_up=True,
    trig="bull",           # none / bull / break
    # ── 거래량 ──
    vol_dry=False,         # (터치) 눌림 구간 거래량 감소: 직전 5봉 평균 < 20봉 평균
    vol_sig=0.0,           # 신호봉 거래량 > 20봉 평균 × x  (0 = 끔)
    vol_break_low=False,   # (복귀) 이탈 구간 평균 거래량 < 이탈 직전 20봉 평균
    # ── 속임수 이탈 복귀 ──
    sweep_line="cloudbot", # 이탈 후 닿을 아래 지지선: spanB / cloudbot / ma120 / any
    sweep_tol=1.0,         # 아래 지지선 +x% 이내까지 내려오면 '닿음'
    reclaim_n=6,           # 선행A 아래 종가가 이어진 봉 수 최대 (이 안에 복귀해야 함)
    max_depth=5.0,         # 선행A 대비 최저점 깊이 최대 %
    reclaim_stop="sweep",  # sweep(속임수 저점 아래) / sup(다시 지지선 아래 종가)
    # ── 1시간봉 돌파 ──
    brk_n=20,              # 직전 N봉 최고가 위 종가
    brk_vol=0.0,           # 돌파봉 거래량 > 20봉 평균 × x (0=끔)
    brk_stop="low",        # fixed(최대 손절%) / low(돌파봉 저가 아래) / ma20(20선 아래)
    # ── 승률 개선 필터 (0 = 끔) ──
    rs_min=None,           # 상대강도: 20일 수익률이 지수보다 x%p 이상 높을 때만 (None=끔)
    ext_max=0.0,           # 과열 제외: 1시간 20선 대비 x% 넘게 위면 안 삼
    d_ext_max=0.0,         # 과열 제외: 일봉 20선 대비 x% 넘게 위면 안 삼
    base_tight=0.0,        # (돌파) 돌파 전 N봉 가격 폭이 x% 이하일 때만 (박스권 돌파)
    close_pos=0.0,         # 신호봉 종가가 봉 범위의 위쪽 x 이상 (0.7 = 위 30% 안에서 마감)
    # ── 대조군 (아무 봉 진입) ──
    rand_p=0.03, rand_seed=1,
    skip_first=True, skip_last=False,
    stop="sup",            # (터치) sup / divlow / fixed / atr
    max_stop=3.0,
    tp1="swing",           # off / swing / R / pct
    tp1_r=1.5, tp1_qty=50, move_be=True,
    fin="nearest",         # off / h4_60 / h4_120 / d60 / d120 / nearest
    ex_bear=True, ex_4hob=True, ex_1hob=False,
    trail="spanA",         # off / spanA / kijun / ma20
    trail_after_tp1=True,
    time_stop=35,
)

_RECLAIM = dict(entry="reclaim", div_type="both", max_stop=5.0, trig="bull", rsi_max=55.0, ma_conf="off")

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
    "⑥ 속임수 복귀": dict(DEFAULT, **_RECLAIM, div_mode="off", hist_up=False),
    "⑦ 속임수 복귀+거래량": dict(DEFAULT, **_RECLAIM, div_mode="off", hist_up=False,
                            vol_break_low=True, vol_sig=1.5),
    "⑧ 속임수 복귀+다이버": dict(DEFAULT, **_RECLAIM, div_mode="or", hist_up=True, vol_break_low=True),
    "⑨ 터치+복귀 둘 다": dict(DEFAULT, entry="both", div_type="both", max_stop=5.0, rsi_max=55.0,
                          vol_sig=1.0),
    "⑩ 1H 돌파": dict(DEFAULT, entry="breakout", htf="d_ma60", bull_cloud=True, rsi_max=100.0, rsi_turn=False,
                     hist_up=False, trig="none", skip_first=True, max_stop=3.0, div_mode="off",
                     tp1="R", tp1_r=2.0, tp1_qty=50, fin="nearest", trail="ma20", time_stop=35),
    "⑪ 1H 돌파+거래량": dict(DEFAULT, entry="breakout", htf="d_ma60", bull_cloud=True, rsi_max=100.0,
                          rsi_turn=False, hist_up=False, trig="none", skip_first=True, max_stop=3.0,
                          div_mode="off", brk_vol=2.0, tp1="R", tp1_r=2.0, tp1_qty=50, fin="nearest",
                          trail="ma20", time_stop=35),
}
# 후보 #1283의 매도 구조 (손절 고정 2.5%, 4%에 절반, 나머지 일봉 120선)
EXIT_1283 = dict(stop="fixed", max_stop=2.5, tp1="pct", tp1_r=3.0, tp1_qty=50, move_be=True, fin="d120",
                 ex_bear=False, ex_4hob=False, ex_1hob=False, trail="off", time_stop=0)
PRESETS["⑫ 1H 돌파 + #1283 매도"] = dict(PRESETS["⑪ 1H 돌파+거래량"], brk_stop="fixed", **EXIT_1283)

SPACE = dict(
    entry=["touch", "reclaim", "both", "breakout"],
    mkt=["off", "ma20", "ma60", "both", "either"],
    rs_min=[None, 0.0, 5.0, 10.0],
    ext_max=[0.0, 3.0, 5.0, 8.0],
    d_ext_max=[0.0, 10.0, 15.0, 25.0],
    base_tight=[0.0, 6.0, 10.0, 15.0],
    close_pos=[0.0, 0.5, 0.7],
    brk_n=[10, 20, 35],
    brk_vol=[0.0, 1.5, 2.0, 3.0],
    brk_stop=["fixed", "low", "ma20"],
    htf=["none", "d_ma20", "d_ma60", "d_cloud", "d_ma60+4h", "d_ma20+4h"],
    sup=["spanA", "kijun", "cloudtop"],
    above_n=[3, 5, 8],
    bull_cloud=[True, False],
    kj_flat=[True, False],
    touch_pct=[0.5, 1.0, 1.5, 2.0],
    min_cloud=[0.0, 0.5, 1.0, 2.0],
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
    vol_sig=[0.0, 1.0, 1.5, 2.0],
    vol_break_low=[True, False],
    sweep_line=["spanB", "cloudbot", "ma120", "any"],
    sweep_tol=[0.5, 1.0, 2.0],
    reclaim_n=[2, 4, 6, 10],
    max_depth=[3.0, 5.0, 8.0],
    reclaim_stop=["sweep", "sup"],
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


def _shift(a, k=1, fill=np.nan):
    out = np.empty_like(a, dtype=float)
    out[:k] = fill
    out[k:] = a[:-k]
    return out


def _div_window(P, cfg, lo_fn):
    """조건에 맞는 강세 다이버전스가 최근 DIV_VALID봉 안에 있었는지 + 그 저점."""
    n = P["n"]
    last_div = np.full(n, -10 ** 9)
    last_low = np.full(n, np.nan)
    for cb, (pb, px, fl) in P["bull_ev"].items():
        if cb >= n or not fl:
            continue

        def hit(name):
            hid, reg = fl.get(name, (False, False))
            return hid or (cfg["div_type"] == "both" and reg)
        d = {"rsi": hit("rsi"), "ppo": hit("ppo"), "or": hit("rsi") or hit("ppo"),
             "and": hit("rsi") and hit("ppo")}[cfg["div_mode"]]
        if not d or not lo_fn(pb, px):
            continue
        last_div[cb] = cb
        last_low[cb] = px
    last_div = np.maximum.accumulate(last_div)
    last_low = pd.Series(last_low).ffill().values
    return (np.arange(n) - last_div) <= DIV_VALID, last_low


def build(P: dict, cfg: dict):
    """반환: (신호, 장중 손절가, 1차 목표가, 지지선, 신호 종류[0=없음 1=터치 2=복귀])"""
    n = P["n"]
    c, l, h, o, v = P["c"], P["l"], P["h"], P["o"], P["v"]
    sup = {"spanA": P["spanA"], "kijun": P["kijun"], "cloudtop": P["cloud_top"]}[cfg["sup"]]
    spanA, spanB = P["spanA"], P["spanB"]
    cloud_bot = np.fmin(spanA, spanB)
    entry = cfg.get("entry", "touch")

    with np.errstate(invalid="ignore", divide="ignore"):
        # ── 공통 필터 ──
        F = np.ones(n, bool)
        htf = cfg["htf"]
        if "d_ma20" in htf:
            F &= P["d_close"] > P["d_ma20"]
        if "d_ma60" in htf:
            F &= P["d_close"] > P["d_ma60"]
        if "cloud" in htf:
            F &= P["d_close"] > P["d_cloud"]
        if "4h" in htf:
            F &= P["h4_close"] > P["h4_ma60"]
        mk = cfg.get("mkt", "off")
        if mk != "off":
            mc_ = P["m_close"]
            ok20 = np.where(np.isnan(P["m_ma20"]), True, mc_ > P["m_ma20"])
            ok60 = np.where(np.isnan(P["m_ma60"]), True, mc_ > P["m_ma60"])
            F &= {"ma20": ok20, "ma60": ok60, "both": ok20 & ok60, "either": ok20 | ok60}[mk]
        if cfg.get("rs_min") is not None:
            F &= np.where(np.isnan(P["rs20"]), False, P["rs20"] >= cfg["rs_min"])
        if cfg.get("ext_max", 0) > 0:
            F &= (c / P["ma20"] - 1) * 100 <= cfg["ext_max"]
        if cfg.get("d_ext_max", 0) > 0:
            F &= np.where(np.isnan(P["d_ext"]), True, P["d_ext"] <= cfg["d_ext_max"])
        if cfg.get("close_pos", 0) > 0:
            rng_ = h - l
            F &= np.where(rng_ > 0, (c - l) / np.where(rng_ > 0, rng_, 1) >= cfg["close_pos"], True)
        if cfg["bull_cloud"]:
            F &= spanA > spanB
        if cfg.get("min_cloud", 0) > 0:
            F &= (spanA - spanB) / c * 100 >= cfg["min_cloud"]
        if cfg["kj_flat"]:
            F &= P["kijun"] >= _shift(P["kijun"], 3)
        if cfg["ma_align"]:
            F &= (P["ma20"] > P["ma60"]) & (P["ma60"] > P["ma120"])
        r = P["rsi"]
        F &= r <= cfg["rsi_max"]
        if cfg["rsi_turn"]:
            F &= r > _shift(r)
        if cfg["hist_up"]:
            F &= P["hist"] > _shift(P["hist"])
        if cfg["trig"] == "bull":
            F &= c > o
        elif cfg["trig"] == "break":
            F &= c > _shift(h)
        if cfg.get("vol_sig", 0) > 0:
            F &= v > P["vol20"] * cfg["vol_sig"]
        if cfg["skip_first"]:
            F &= P["hour"] != 9
        if cfg.get("skip_last"):
            F &= P["hour"] != 15

        def near(m, ref):
            return np.abs(m - ref) / ref * 100 <= cfg["ma_conf_pct"]

        def ma_conf(ref):
            mc = cfg["ma_conf"]
            if mc == "off":
                return np.ones(n, bool)
            return {
                "60or120": near(P["ma60"], ref) | near(P["ma120"], ref),
                "both": near(P["ma60"], ref) & near(P["ma120"], ref),
                "60": near(P["ma60"], ref), "120": near(P["ma120"], ref),
                "any3": near(P["ma20"], ref) | near(P["ma60"], ref) | near(P["ma120"], ref),
            }[mc]

        above_cnt = pd.Series((c > P["cloud_top"]).astype(int))
        hard = c * (1 - cfg["max_stop"] / 100)
        sup_stop = sup * (1 - STOP_BUF / 100)

        # ── A. 지지선 터치 ──
        T = np.zeros(n, bool)
        stop_t = np.full(n, np.nan)
        if entry in ("touch", "both"):
            T = above_cnt.rolling(cfg["above_n"] + TOUCH_LB, min_periods=1).sum().values >= cfg["above_n"]
            touch = (l <= sup * (1 + cfg["touch_pct"] / 100)).astype(int)
            T &= pd.Series(touch).rolling(TOUCH_LB + 1, min_periods=1).max().values > 0
            T &= c > sup
            T &= ma_conf(sup)
            if cfg["vol_dry"]:
                T &= P["vol5"] < P["vol20"]
            last_low = np.full(n, np.nan)
            if cfg["div_mode"] != "off":
                ok_d, last_low = _div_window(P, cfg, lambda pb, px: not np.isnan(sup[pb]) and
                                             sup[pb] * (1 - cfg["max_stop"] / 100) <= px <= sup[pb] * (1 + cfg["touch_pct"] / 100))
                T &= ok_d
            st = cfg["stop"]
            if st == "sup":
                calc = sup_stop
            elif st == "divlow":
                calc = np.where(np.isnan(last_low), sup_stop, last_low * (1 - STOP_BUF / 100))
            elif st == "fixed":
                calc = hard
            else:
                calc = c - P["atr"] * ATR_MULT
            stop_t = np.fmax(calc, hard)

        # ── B. 속임수 이탈 후 복귀 ──
        R = np.zeros(n, bool)
        stop_r = np.full(n, np.nan)
        if entry in ("reclaim", "both"):
            below = _nanb(c < sup)
            grp = np.cumsum(~below)
            rl = pd.Series(below.astype(int)).groupby(grp).cumsum().values       # 연속 이탈 봉 수
            run_low = pd.Series(np.where(below, l, np.inf)).groupby(grp).cummin().values
            sl = P["sweep_lines"][cfg["sweep_line"]]
            tflag = np.zeros(n, bool)
            for line in sl:
                tflag |= _nanb(l <= line * (1 + cfg["sweep_tol"] / 100))
            run_touch = pd.Series((tflag & below).astype(int)).groupby(grp).cummax().values > 0
            run_vol = pd.Series(np.where(below, v, 0.0)).groupby(grp).cumsum().values / np.maximum(rl, 1)

            L = _shift(rl.astype(float), 1, 0).astype(int)                         # 복귀 직전까지 이탈 길이
            idx = np.arange(n)
            pre = np.clip(idx - L - 1, 0, n - 1)                                   # 이탈 시작 직전 봉
            sweep_low = np.fmin(_shift(run_low, 1, np.inf), l)
            above_pre = above_cnt.rolling(cfg["above_n"], min_periods=1).sum().values[pre]

            R = (c > sup) & (L >= 1) & (L <= cfg["reclaim_n"]) & (idx - L - 1 >= 0)
            R &= (_shift(run_touch.astype(float), 1, 0) > 0) | tflag
            R &= (sup - sweep_low) / sup * 100 <= cfg["max_depth"]
            R &= above_pre >= cfg["above_n"]
            R &= ma_conf(sup) | ma_conf(cloud_bot)
            if cfg.get("vol_break_low"):
                R &= _shift(run_vol, 1) < P["vol20"][pre]
            if cfg["div_mode"] != "off":
                ok_d, _ = _div_window(P, cfg, lambda pb, px: not np.isnan(sup[pb]) and
                                      sup[pb] * (1 - cfg["max_depth"] / 100) <= px <= sup[pb] * (1 + cfg["touch_pct"] / 100))
                R &= ok_d
            if cfg.get("reclaim_stop", "sweep") == "sweep":
                stop_r = np.fmax(sweep_low * (1 - STOP_BUF / 100), hard)
            else:
                stop_r = hard

        # ── C. 1시간봉 돌파 ──
        Bk = np.zeros(n, bool)
        stop_b = np.full(n, np.nan)
        if entry == "breakout":
            prior_hi = pd.Series(h).rolling(cfg["brk_n"], min_periods=cfg["brk_n"]).max().shift(1).values
            Bk = (c > prior_hi) & (c > P["cloud_top"])
            if cfg.get("base_tight", 0) > 0:
                prior_lo = pd.Series(l).rolling(cfg["brk_n"], min_periods=cfg["brk_n"]).min().shift(1).values
                Bk &= (prior_hi / prior_lo - 1) * 100 <= cfg["base_tight"]
            if cfg.get("brk_vol", 0) > 0:
                Bk &= v > P["vol20"] * cfg["brk_vol"]
            bs = cfg.get("brk_stop", "low")
            if bs == "low":
                stop_b = np.fmax(l * (1 - STOP_BUF / 100), hard)
            elif bs == "ma20":
                stop_b = np.fmax(P["ma20"] * (1 - STOP_BUF / 100), hard)
            else:
                stop_b = hard

        # ── D. 대조군: 상승 추세(일봉 60선 위 + 1시간 구름 위)의 아무 봉 ──
        X = np.zeros(n, bool)
        if entry == "random":
            seed = int(cfg.get("rand_seed", 1)) * 100003 + int(abs(np.nansum(c[:50])) % 1_000_003)
            rng = np.random.default_rng(seed)
            X = _nanb((P["d_close"] > P["d_ma60"]) & (c > P["cloud_top"])) & (rng.random(n) < cfg.get("rand_p", 0.03))

        T = _nanb(T & F)
        R = _nanb(R & F)
        Bk = _nanb(Bk & F)
        kind = np.where(X, 3, np.where(Bk, 4, np.where(R, 2, np.where(T, 1, 0))))
        ent_stop_calc = np.where(kind == 2, stop_r, np.where(kind == 4, stop_b, np.where(kind == 3, hard, stop_t)))
        # 터치+지지선 이탈 손절은 장중엔 하드스탑, 종가 이탈은 시뮬레이션에서 처리
        risk = c - ent_stop_calc
        ok = (kind > 0) & (risk > c * 0.003)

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

        ent_stop = np.where((kind == 1) & (cfg["stop"] == "sup"), hard, ent_stop_calc)

    ok[:150] = False  # 지표 워밍업
    ok = _nanb(ok)
    kind = np.where(ok, kind, 0)
    return ok, ent_stop, tp1, sup, kind


def simulate(P: dict, cfg: dict, start_i: int = 0, end_i: int | None = None):
    sig, ent_stop, tp1_arr, sup, kind = build(P, cfg)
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
        sup_exit = (kind[s] == 1 and cfg["stop"] == "sup") or (kind[s] == 2 and cfg.get("reclaim_stop") == "sup")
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
            if l[j] <= stop_use:
                pnl += sell(min(o[j], stop_use), rem)
                rem = 0
                reason = "본절/잔량손절" if tp1_done else "손절"
                exit_j = j
                break
            if has_tp1 and not tp1_done and h[j] >= tp1:
                q = min(rem, cfg["tp1_qty"] / 100)
                pnl += sell(max(o[j], tp1), q)
                rem -= q
                tp1_done = True
                if rem <= 1e-9:
                    reason = "1차익절(전량)"
                    exit_j = j
                    break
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
            in_profit = c[j] > entry
            if sup_exit and c[j] < sup_stop_line[j]:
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
        trades.append((P["index"][e], P["index"][exit_j], pnl, exit_j - e + 1, reason,
                       {1: "터치", 2: "복귀", 3: "랜덤", 4: "돌파"}.get(int(kind[s]), "터치")))
        free_from = exit_j
    return trades


# ───────────────────────── 성과 지표 ─────────────────────────
def stats(trades, size=0.30):
    if not trades:
        return dict(n=0, win=0.0, avg=0.0, pf=0.0, total=0.0, mdd=0.0, hold=0.0, score=-99.0, payoff=0.0)
    tr = sorted(trades, key=lambda t: t[1])
    r = np.array([t[2] for t in tr])
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumprod(1 + r * size)
    peak = np.maximum.accumulate(eq)
    mdd = ((eq - peak) / peak).min()
    sd = r.std(ddof=1) if len(r) > 1 else 0
    score = (r.mean() / sd * np.sqrt(len(r))) if sd > 0 else 0.0
    aw = r[r > 0].mean() if (r > 0).any() else 0.0
    al = -r[r <= 0].mean() if (r <= 0).any() else 0.0
    return dict(
        payoff=float(aw / al) if al > 0 else 0.0,
        n=len(r), win=float((r > 0).mean() * 100), avg=float(r.mean() * 100),
        pf=float(pos / neg) if neg > 0 else float("inf") if pos > 0 else 0.0,
        total=float((eq[-1] - 1) * 100), mdd=float(mdd * 100),
        hold=float(np.mean([t[3] for t in tr])), score=float(score),
    )
