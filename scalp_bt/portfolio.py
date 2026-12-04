"""포트폴리오 시뮬레이션 – 실제 계좌처럼.

- 시작 자금 1,500만 원, 동시 보유 최대 N종목, 진입할 때 '현재 평가금액 ÷ N' 만큼 투입
- 같은 시각에 신호가 여러 개면 거래대금 큰 종목부터, 자리가 없으면 건너뜀
- 매일 장 마감 종가로 보유 종목을 평가해서 낙폭(MDD) 계산
- 거래별 손익은 백테스트와 같은 규칙(비용 포함), 분할 익절은 청산 시점에 반영
"""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd

import engine as E

CAPITAL = 15_000_000


def _daily_close(P):
    s = pd.Series(P["c"], index=P["index"])
    return s.groupby(s.index.date).last()


def collect(PS, cfg, values: dict):
    """모든 종목의 거래 목록 (종목별로는 겹치지 않음)."""
    trades, closes = [], {}
    for label, P in PS:
        closes[label] = _daily_close(P)
        idx = P["index"]
        for t in E.simulate(P, cfg, 0, P["n"]):
            ent_i = int(np.searchsorted(idx.values, np.datetime64(t[0].tz_convert("UTC").tz_localize(None))))
            trades.append(dict(sym=label, t_in=t[0], t_out=t[1], pnl=t[2], px_in=P["o"][ent_i] * (1 + E.SLIP),
                               open_end=t[4] == "보유중", value=values.get(label, 0.0)))
    return trades, closes


def run(trades, closes, max_pos: int, split=None, capital: float = CAPITAL):
    if not trades:
        return None
    ev = []
    for i, t in enumerate(trades):
        ev.append((t["t_in"], 1, -t["value"], i))     # 진입 (같은 시각이면 거래대금 큰 순)
    ev.sort()
    cash = capital
    open_pos = {}            # i -> 투입금
    exits = []               # (t_out, i)
    taken = []
    days = sorted({d for s in closes.values() for d in s.index})
    day_i = 0
    curve = []

    def book_equity():
        return cash + sum(open_pos.values())

    def mark(day):
        val = cash
        for i, alloc in open_pos.items():
            t = trades[i]
            cs = closes[t["sym"]]
            px = cs.get(day, np.nan)
            if np.isnan(px):
                prev = cs[cs.index <= day]
                px = prev.iloc[-1] if len(prev) else t["px_in"]
            val += alloc * px / t["px_in"]
        return val

    def close_until(ts):
        nonlocal cash
        while exits and exits[0][0] <= ts:
            _, i = heapq.heappop(exits)
            cash += open_pos.pop(i) * (1 + trades[i]["pnl"])

    def advance_days(ts):
        nonlocal day_i
        while day_i < len(days) and (ts is None or pd.Timestamp(days[day_i]) < pd.Timestamp(ts.date())):
            d = days[day_i]
            end_of_day = pd.Timestamp(d).tz_localize(ts.tz if ts is not None else "Asia/Seoul") + pd.Timedelta(hours=16)
            close_until(end_of_day)
            curve.append((pd.Timestamp(d), mark(d), len(open_pos)))
            day_i += 1

    for t_in, _, _, i in ev:
        advance_days(t_in)
        close_until(t_in)
        if len(open_pos) >= max_pos:
            continue
        alloc = min(book_equity() / max_pos, cash)
        if alloc < book_equity() / max_pos * 0.5:
            continue
        cash -= alloc
        open_pos[i] = alloc
        heapq.heappush(exits, (trades[i]["t_out"], i))
        taken.append(i)
    advance_days(None)
    close_until(pd.Timestamp("2100-01-01", tz="UTC"))

    eq = pd.DataFrame(curve, columns=["date", "equity", "positions"]).set_index("date")
    if eq.empty:
        return None
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    final = eq["equity"].iloc[-1]
    peak = eq["equity"].cummax()
    mdd = ((eq["equity"] - peak) / peak).min()
    tk = [trades[i] for i in taken]
    r = np.array([t["pnl"] for t in tk])
    months = max(years * 12, 1e-9)
    monthly = eq["equity"].resample("ME").last().pct_change().dropna()
    out = dict(
        최대보유=max_pos, 최종금액=final, 총수익률=(final / capital - 1) * 100,
        연환산=((final / capital) ** (1 / years) - 1) * 100, MDD=mdd * 100,
        거래수=len(tk), 월평균거래=len(tk) / months, 승률=(r > 0).mean() * 100 if len(r) else 0,
        평균수익=r.mean() * 100 if len(r) else 0,
        손익비=(r[r > 0].mean() / -r[r <= 0].mean()) if (r > 0).any() and (r <= 0).any() else 0,
        평균이익=r[r > 0].mean() * 100 if (r > 0).any() else 0,
        평균손실=r[r <= 0].mean() * 100 if (r <= 0).any() else 0,
        평균보유일=np.mean([(t["t_out"] - t["t_in"]).days for t in tk]) if tk else 0,
        자금사용률=(eq["positions"] / max_pos).mean() * 100,
        플러스월비율=(monthly > 0).mean() * 100 if len(monthly) else 0,
        최악의달=monthly.min() * 100 if len(monthly) else 0,
        놓친신호=len(trades) - len(tk),
    )
    if split is not None:
        sd = pd.Timestamp(split.date())
        a, b = eq[eq.index < sd], eq[eq.index >= sd]
        if len(a) > 1:
            out["학습구간수익"] = (a["equity"].iloc[-1] / a["equity"].iloc[0] - 1) * 100
            ya = max((a.index[-1] - a.index[0]).days / 365.25, 0.1)
            out["학습연환산"] = ((a["equity"].iloc[-1] / a["equity"].iloc[0]) ** (1 / ya) - 1) * 100
        if len(b) > 1:
            out["검증구간수익"] = (b["equity"].iloc[-1] / b["equity"].iloc[0] - 1) * 100
            yb = max((b.index[-1] - b.index[0]).days / 365.25, 0.1)
            out["검증연환산"] = ((b["equity"].iloc[-1] / b["equity"].iloc[0]) ** (1 / yb) - 1) * 100
            pb = b["equity"].cummax()
            out["검증MDD"] = ((b["equity"] - pb) / pb).min() * 100
    return out, eq, monthly


def report(results: list[tuple[str, dict]], best_name: str, best_monthly: pd.Series, header: list[str]) -> str:
    cols = ["최대보유", "총수익률", "연환산", "MDD", "학습구간수익", "검증구간수익", "검증MDD", "거래수", "월평균거래",
            "승률", "손익비", "평균수익", "평균보유일", "자금사용률", "플러스월비율", "최악의달"]
    md = header + ["| 후보 | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, o in results:
        vals = []
        for c in cols:
            v = o.get(c, np.nan)
            vals.append("-" if v is None or (isinstance(v, float) and np.isnan(v)) else
                        (f"{v:.0f}" if c in ("최대보유", "거래수") else f"{v:.1f}"))
        md.append(f"| {name} | " + " | ".join(vals) + " |")
    md += ["", f"## 월별 수익률 – {best_name}", "| 월 | 수익률% |", "|---|---|"]
    for d, v in best_monthly.items():
        md.append(f"| {d:%Y-%m} | {v * 100:.1f} |")
    return "\n".join(md)
