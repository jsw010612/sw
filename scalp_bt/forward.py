"""전진 기록 (가상 매매): 고정 후보들을 FORWARD_START 이후 실제로 돌렸다면 어땠을지 매일 갱신.

규칙은 백테스트와 똑같고, 데이터는 매일 쌓이는 것만 사용 → 과거에 맞춘 결과가 아닌 '앞으로의' 성적.
결과: results/forward_report.md, results/forward_trades.csv
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

import engine as E

FORWARD_START = "2026-12-07"   # 전진 기록 시작일 (이 날 이후 신호만 셈)


def run_forward(PS, cands: dict, res_dir, tz="Asia/Seoul"):
    start = pd.Timestamp(FORWARD_START, tz=tz)
    rows, today = [], []
    last_bar = max(P["index"][-1] for _, P in PS)
    for cname, cfg in cands.items():
        for label, P in PS:
            idx = P["index"]
            k = int(np.searchsorted(idx.values, np.datetime64(start.tz_convert("UTC").tz_localize(None))))
            if k < P["n"] - 1:
                for t in E.simulate(P, cfg, k, P["n"]):
                    rows.append(dict(후보=cname, 종목=label, 진입=t[0], 청산=t[1] if t[4] != "보유중" else "",
                                     수익률=round(t[2] * 100, 2), 보유봉=t[3], 사유=t[4], 진입방식=t[5]))
            ok, st, tp, sup, kind = E.build(P, cfg)
            if ok[-1] and idx[-1] == last_bar:
                today.append(dict(후보=cname, 종목=label, 신호봉=idx[-1], 종가=P["c"][-1],
                                  손절=round(float(st[-1]), 0), 목표1=round(float(tp[-1]), 0) if not np.isnan(tp[-1]) else "-",
                                  진입방식={1: "터치", 2: "복귀", 3: "랜덤", 4: "돌파"}.get(int(kind[-1]), "")))
    tr = pd.DataFrame(rows)
    res_dir.mkdir(exist_ok=True)
    tr.to_csv(res_dir / "forward_trades.csv", index=False, encoding="utf-8-sig")

    md = [f"# 전진 기록 (가상 매매) – {datetime.now():%Y-%m-%d %H:%M} 갱신", "",
          f"- 시작일 {FORWARD_START}, 마지막 데이터 {last_bar:%Y-%m-%d %H:%M}, 종목 {len(PS)}개",
          "- 백테스트와 같은 규칙. 신호 다음 봉 시가 진입, 비용 포함. '보유중'은 마지막 종가 기준 평가", ""]
    md += ["## 후보별 성적", "| 후보 | 거래 | 청산 완료 | 보유중 | 승률% | 평균% | PF | 누적%(30% 투입) |", "|---|---|---|---|---|---|---|---|"]
    for cname in cands:
        sub = tr[tr["후보"] == cname] if len(tr) else tr
        if not len(sub):
            md.append(f"| {cname} | 0 | 0 | 0 | - | - | - | - |")
            continue
        r = sub["수익률"].values / 100
        pos, neg = r[r > 0].sum(), -r[r < 0].sum()
        eq = np.prod(1 + r * 0.30) - 1
        md.append(f"| {cname} | {len(sub)} | {(sub['사유'] != '보유중').sum()} | {(sub['사유'] == '보유중').sum()} | "
                  f"{(r > 0).mean() * 100:.0f} | {r.mean() * 100:.2f} | {pos / neg if neg > 0 else float('inf'):.2f} | {eq * 100:.1f} |")
    md += ["", "## 마지막 봉에서 나온 새 신호 (다음 봉 시가 진입 대상)"]
    if today:
        t = pd.DataFrame(today)
        md += ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        for _, r in t.iterrows():
            md.append("| " + " | ".join(str(v) for v in r.values) + " |")
    else:
        md.append("_없음_")
    md += ["", "## 최근 거래 20건"]
    if len(tr):
        rec = tr.sort_values("진입", ascending=False).head(20)
        md += ["| " + " | ".join(rec.columns) + " |", "|" + "---|" * len(rec.columns)]
        for _, r in rec.iterrows():
            md.append("| " + " | ".join(str(v) for v in r.values) + " |")
    else:
        md.append("_아직 없음_")
    text = "\n".join(md)
    (res_dir / "forward_report.md").write_text(text, encoding="utf-8")
    print(text[:2500])
