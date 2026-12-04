"""매수 문제인가, 매도 문제인가 – 진단.

1) 매수 자리 품질: 매도 규칙 없이, 신호 다음 봉 시가에 샀다고 보고
   7·14·35·70봉 뒤 수익, 그 사이 최대 상승폭(MFE)·최대 하락폭(MAE)을 잰다.
   같은 상승 추세(일봉 60선 위 + 1시간 구름 위)의 아무 봉에서 샀을 때(기준선)와 비교.
2) 단순 매도 격자: 목표 % × 손절 % 중 먼저 닿는 쪽으로 청산 (최대 70봉)
3) 매도 규칙 스윕: 매수 조건은 고정, 매도 관련 설정만 수백 가지로 바꿔 시뮬레이션
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

import engine as E

HS = [7, 14, 35, 70]
TPS = [0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
SLS = [0.02, 0.03, 0.05, 0.08]
RACE_WIN = 70
SIG_GAP = 5          # 같은 자리 중복 신호 제외 (5봉 안의 신호는 하나로)

EXIT_KEYS = ["stop", "max_stop", "reclaim_stop", "tp1", "tp1_r", "tp1_qty", "fin",
             "ex_bear", "ex_4hob", "ex_1hob", "trail", "time_stop"]


def _net(px_exit, ent):
    return px_exit * (1 - E.SLIP) * (1 - E.FEE - E.TAX) / (ent * (1 + E.FEE)) - 1


def _signals(P, cfg):
    ok, *_ = E.build(P, cfg)
    keep, last = [], -10 ** 9
    for s in np.flatnonzero(ok):
        if s - last >= SIG_GAP:
            keep.append(s)
            last = s
    return np.array(keep, int)


def _baseline(P, step=5):
    with np.errstate(invalid="ignore"):
        m = (P["d_close"] > P["d_ma60"]) & (P["c"] > P["cloud_top"])
    m = np.nan_to_num(m, nan=0).astype(bool)
    m[:150] = False
    return np.flatnonzero(m)[::step]


def _measure(P, sigs, split64, race=True):
    o, h, l, c, n = P["o"], P["h"], P["l"], P["c"], P["n"]
    tidx = P["index"].values
    rows = []
    for s in sigs:
        e = s + 1
        if e >= n:
            continue
        ent = o[e] * (1 + E.SLIP)
        rec = {"검증": bool(tidx[s] >= split64)}
        for H in HS:
            j = e + H
            if j > n:
                rec[f"f{H}"] = rec[f"mfe{H}"] = rec[f"mae{H}"] = np.nan
                continue
            rec[f"f{H}"] = _net(c[j - 1], ent)
            rec[f"mfe{H}"] = h[e:j].max() / ent - 1
            rec[f"mae{H}"] = l[e:j].min() / ent - 1
        if race:
            end = min(e + RACE_WIN, n)
            sh, sl_ = h[e:end], l[e:end]
            for tp in TPS:
                ht = np.flatnonzero(sh >= ent * (1 + tp))
                ft = ht[0] if len(ht) else 10 ** 9
                for sl in SLS:
                    hs = np.flatnonzero(sl_ <= ent * (1 - sl))
                    fs = hs[0] if len(hs) else 10 ** 9
                    if fs <= ft and fs < 10 ** 9:
                        px = min(o[e + fs], ent * (1 - sl))
                    elif ft < 10 ** 9:
                        px = max(o[e + ft], ent * (1 + tp))
                    else:
                        px = c[end - 1]
                    rec[f"r{int(tp * 100)}_{int(sl * 100)}"] = _net(px, ent)
        rows.append(rec)
    return rows


def entry_quality(PS, cfg, split):
    split64 = np.datetime64(split.tz_convert("UTC").tz_localize(None))
    sig_rows, base_rows = [], []
    for _, P in PS:
        sig_rows += _measure(P, _signals(P, cfg), split64, race=True)
    return pd.DataFrame(sig_rows)


def baseline_quality(PS, split):
    split64 = np.datetime64(split.tz_convert("UTC").tz_localize(None))
    rows = []
    for _, P in PS:
        rows += _measure(P, _baseline(P), split64, race=False)
    return pd.DataFrame(rows)


def summarize_fwd(df: pd.DataFrame) -> dict:
    out = {"n": len(df)}
    for H in HS:
        f = df[f"f{H}"].dropna()
        out[f"f{H}"] = f.mean() * 100 if len(f) else np.nan
        out[f"w{H}"] = (f > 0).mean() * 100 if len(f) else np.nan
        out[f"mfe{H}"] = df[f"mfe{H}"].mean() * 100 if len(f) else np.nan
        out[f"mae{H}"] = df[f"mae{H}"].mean() * 100 if len(f) else np.nan
    out["mfe35_5"] = (df["mfe35"] >= 0.05).mean() * 100 if len(df) else np.nan
    return out


def race_table(df: pd.DataFrame):
    cols = [c for c in df.columns if c.startswith("r")]
    res = []
    for col in cols:
        tp, sl = col[1:].split("_")
        row = {"목표%": int(tp), "손절%": int(sl)}
        for lab, part in (("학습", df[~df["검증"]]), ("검증", df[df["검증"]])):
            r = part[col].dropna()
            pos, neg = r[r > 0].sum(), -r[r < 0].sum()
            row[f"{lab}_n"] = len(r)
            row[f"{lab}_평균%"] = r.mean() * 100 if len(r) else np.nan
            row[f"{lab}_승률%"] = (r > 0).mean() * 100 if len(r) else np.nan
            row[f"{lab}_PF"] = pos / neg if neg > 0 else np.nan
        res.append(row)
    return pd.DataFrame(res).sort_values("학습_평균%", ascending=False)


def exit_variants(base: dict, n: int, seed: int):
    rng = random.Random(seed)
    items, seen = [], set()
    while len(items) < n and len(seen) < n * 10:
        cfg = dict(base)
        for k in EXIT_KEYS:
            cfg[k] = rng.choice(E.SPACE[k])
        key = tuple(cfg[k] for k in EXIT_KEYS)
        if key in seen:
            continue
        seen.add(key)
        desc = ", ".join(f"{k}={cfg[k]}" for k in EXIT_KEYS)
        items.append((f"매도변형 {desc}", cfg))
    return items


def _fmt(v, d=2):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def fwd_md(rows: list[tuple[str, dict]]) -> str:
    head = ["구분", "신호 수"] + [f"{H}봉 수익%" for H in HS] + [f"{H}봉 승률%" for H in (14, 35)] + \
           ["35봉 최대상승%", "35봉 최대하락%", "35봉 안에 +5% 닿은 비율%"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in rows:
        vals = [name, str(s["n"])] + [_fmt(s[f"f{H}"]) for H in HS] + [_fmt(s[f"w{H}"], 1) for H in (14, 35)] + \
               [_fmt(s["mfe35"]), _fmt(s["mae35"]), _fmt(s["mfe35_5"], 1)]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def race_md(rt: pd.DataFrame, top=6) -> str:
    head = ["목표%", "손절%", "학습 n", "학습 평균%", "학습 승률%", "학습 PF", "검증 n", "검증 평균%", "검증 승률%", "검증 PF"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in rt.head(top).iterrows():
        lines.append("| " + " | ".join([str(int(r["목표%"])), str(int(r["손절%"])), str(int(r["학습_n"])), _fmt(r["학습_평균%"]),
                                         _fmt(r["학습_승률%"], 1), _fmt(r["학습_PF"]), str(int(r["검증_n"])),
                                         _fmt(r["검증_평균%"]), _fmt(r["검증_승률%"], 1), _fmt(r["검증_PF"])]) + " |")
    return "\n".join(lines)


def verdict(sig_tr, sig_te, base_tr, base_te, cur_row, best_exit_row) -> list[str]:
    e_tr = sig_tr["f35"] - base_tr["f35"]
    e_te = sig_te["f35"] - base_te["f35"]
    out = [f"- 매수 자리 우위 (35봉 수익, 신호 − 아무 봉): 학습 {_fmt(e_tr)}%p / 검증 {_fmt(e_te)}%p"]
    if np.isnan(e_tr) or np.isnan(e_te):
        out.append("  → 신호가 너무 적어 판단 불가")
    elif e_tr > 0.5 and e_te > 0.5:
        out.append("  → **매수 자리는 좋음** (아무 데서나 산 것보다 확실히 나음)")
    elif e_tr <= 0 and e_te <= 0:
        out.append("  → **매수 자리 자체가 문제** (아무 봉에서 산 것과 다를 게 없거나 더 나쁨)")
    else:
        out.append("  → 매수 자리 우위가 약하거나 기간마다 다름")
    mfe = (sig_tr["mfe35"] + sig_te["mfe35"]) / 2
    out.append(f"- 35봉 안 평균 최대 상승폭 {_fmt(mfe)}% vs 현재 매도 규칙의 거래당 평균 {_fmt(cur_row['전체_avg'])}%")
    if best_exit_row is not None:
        out.append(f"- 매도 규칙만 바꾼 최고 조합: 학습 PF {_fmt(best_exit_row['학습_pf'])} / 검증 PF {_fmt(best_exit_row['검증_pf'])}"
                   f" (현재: 학습 {_fmt(cur_row['학습_pf'])} / 검증 {_fmt(cur_row['검증_pf'])})")
        if best_exit_row["검증_pf"] > 1.2 and cur_row["검증_pf"] < 1.0:
            out.append("  → **매도 규칙을 바꾸면 살아남 = 매도 문제가 큼**")
        elif best_exit_row["검증_pf"] < 1.0:
            out.append("  → 매도 규칙을 어떻게 바꿔도 검증에서 손실 = 매도만의 문제는 아님")
    return out
