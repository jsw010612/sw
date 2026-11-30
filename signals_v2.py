"""
자동매매용 신호 — 백테스트(경로저장·엄격 조건)와 똑같은 계산으로 '오늘 장 마감 기준' 새 신호를 찾아
state/signals_v2.json 에 저장 (자동매매 프로그램이 저녁에 읽어감)

엄격 조건: 52주 고점 대비 -50% 이상 · 5파 깊이 1.4 이상 · 월봉 RSI 30 미만 · 코스피 120일선 아래 · 새 점수 '강'
"""
import json
import time
from datetime import timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import scan
import strategy as S
import deep_backtest as DB
import score_backtest as SB
import stop_backtest as SBT
from analysis import analyze_frame, to_week
from ma_backtest import htf_ma, log

# 조건 (바꾸려면 여기만) — 백테스트에서 검증한 값
DD52_MIN, DEPTH_MIN, MRSI_MAX, KGAP_MAX = 50.0, 1.4, 30.0, 0.0
HISCORE = 79.0          # 엄격 조건 신호들의 점수 중앙값 (이상이면 불타기 점수 +1)
LOOKBACK = 1            # 마지막 봉(오늘) 신호만. 스캔이 하루 빠졌을 때 대비하려면 2~3
KST = timezone(timedelta(hours=9))


def now_kst():
    return datetime.now(KST)


def market_closed_today():
    """오늘 일봉이 완성됐는지 (평일 15:40 이후). 아니면 오늘 봉은 빼고 계산"""
    n = now_kst()
    return n.weekday() >= 5 or n.strftime("%H:%M") >= "15:40"


def one(s, kp, rules):
    d1 = scan.naver_daily(s["code"], 800, s.get("market", "KS"))
    if d1 is None or len(d1) < 300:
        return []
    d1 = d1[~d1.index.duplicated()].sort_index()
    today = pd.Timestamp(now_kst().date())
    if not market_closed_today() and len(d1) and d1.index[-1] >= today:
        d1 = d1[d1.index < today]          # 장중 미완성 봉 제외
    n = len(d1)
    C, H, V = (d1[c].to_numpy(float) for c in ("close", "high", "volume"))
    k = kp.reindex(d1.index, method="ffill")
    kg = ((k / k.rolling(120).mean() - 1) * 100).to_numpy()
    cands = []
    dev = []
    analyze_frame(d1, 1, SBT.P, dev)
    cands += [(i, sn, False) for i, sn in dev]
    wk = to_week(d1)
    wev = []
    analyze_frame(wk, 1, SBT.P, wev)
    for j, sn in wev:
        kk = d1.index.searchsorted(wk.index[j] + pd.Timedelta(days=6), side="right") - 1
        if kk >= 0:
            cands.append((int(kk), sn, True))
    # 다음 거래일 기준 주봉·월봉 이평선 (백테스트는 매수일 값 사용)
    nxt = d1.index[-1] + pd.offsets.BDay(1)
    dx = pd.concat([d1, d1.iloc[[-1]].set_axis([nxt])])
    levels = [htf_ma(dx, f, m)[-1] for f, m in (("W", 60), ("W", 120), ("M", 60), ("M", 120))]
    out, seen = [], set()
    for det_i, snap, wb in cands:
        if det_i < n - LOOKBACK or (det_i, wb) in seen:
            continue
        seen.add((det_i, wb))
        entry, l5 = C[det_i], float(snap["l5p"])      # 매수가는 내일 시가 → 오늘 종가로 추정
        if not entry > l5 or not np.isfinite(snap["depth"]) or snap["depth"] < 1.0:
            continue
        hi = H[max(0, det_i - 249):det_i + 1].max()
        if hi <= 0 or (1 - C[det_i] / hi) * 100 < 30 or (1 - l5 / entry) * 100 > 40:
            continue
        kgap = float(kg[det_i]) if np.isfinite(kg[det_i]) else 0.0
        f = SB.features_at(d1, det_i, snap, wb, kgap, entry)
        new = SB.score_of(f, rules)
        strict = (f["dd52"] >= DD52_MIN and f["depth"] >= DEPTH_MIN and f["mrsi"] < MRSI_MAX
                  and kgap <= KGAP_MAX and new >= rules["strong"])
        if not strict:
            continue
        out.append(dict(code=s["code"], name=s["name"], market=s.get("market", "KS"),
                        date=d1.index[det_i].strftime("%Y-%m-%d"), close=float(C[det_i]), l5p=l5,
                        levels=[round(float(x), 2) for x in levels if np.isfinite(x)],
                        score=round(new, 1), hiscore=bool(new >= HISCORE),
                        val20=round(float(np.mean(C[-20:] * V[-20:])) / 1e8, 2),
                        dd52=round(f["dd52"], 1), depth=round(f["depth"], 2), mrsi=round(f["mrsi"], 1),
                        kgap=round(kgap, 2), weekly=bool(wb)))
    return out


def main():
    t0 = time.time()
    rules = json.loads((scan.STATE / "score_rules.json").read_text(encoding="utf-8"))
    scan.probe_sources()
    kp = DB.kospi()
    if kp is None:
        raise SystemExit("코스피 지수 못 받음")
    if not market_closed_today():
        kp = kp[kp.index < pd.Timestamp(now_kst().date())]
        log("장 마감 전 실행 → 어제까지 일봉으로 계산")
    uni = scan.fetch_universe()
    sigs, done, err = [], [0], [0]

    def job(s):
        try:
            return one(s, kp, rules)
        except Exception as e:
            err[0] += 1
            return []
        finally:
            done[0] += 1
            if done[0] % 500 == 0:
                log(f"  {done[0]}/{len(uni)}")

    with ThreadPoolExecutor(scan.WORKERS) as ex:
        for r in ex.map(job, uni):
            sigs += r
    sigs.sort(key=lambda x: -x["score"])
    kgap_now = float((kp.iloc[-1] / kp.rolling(120).mean().iloc[-1] - 1) * 100)
    data = dict(updated=now_kst().strftime("%Y-%m-%d %H:%M"), market_date=str(kp.index[-1].date()),
                kospi_vs_120=round(kgap_now, 2), scanned=len(uni), errors=err[0], signals=sigs)
    (scan.STATE / "signals_v2.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"신호 {len(sigs)}건 · {len(uni)}종목 · 오류 {err[0]} · {time.time() - t0:.0f}초")
    if sigs:
        scan.push("자동매매 신호", " · ".join(f"{x['name']}({x['score']:.0f})" for x in sigs[:10]), priority=4)


if __name__ == "__main__":
    main()
