"""메인2 (1시간봉 돌파) — 신호·청산 판단의 순수 계산 부분

GitHub(scalp_bt/main2_watch.py)이 매일 16:40 에 만든 감시목록(state/main2_watch.json)의 기준값과
서버가 한국투자 API 로 모은 '오늘 1시간봉'만으로 판단합니다. pandas 없이 돌아가게 순수 파이썬으로 씀.

기준 구현: scalp_bt/engine.py 의 build() · simulate() (candidates.json 의 "★ 메인2")
  - 1시간봉: 09·10·11·12·13시 봉은 60분, 14시 봉은 14:00~15:19 (야후 데이터와 같게, 15:20 이후 동시호가 제외)
  - 진입: 신호봉 다음 봉 시가 / 손절: 신호봉 종가 −5% (engine 의 hard stop) / 목표: 일봉 60일선(전날 값)이
    진입가 +3% 넘을 때만 / 시간 손절: 신호봉 뒤 35봉째 이후 종가가 진입가 +0.5% 미만이면 다음 봉 시가에 매도
"""

BAR_HOURS = (9, 10, 11, 12, 13, 14)      # 하루 1시간봉 6개
LAST_BAR_END = (15, 20)                  # 14시 봉은 15:20 에 끝남

DEFAULT = dict(brk_n=20, brk_vol=1.5, max_stop=5.0, min_tgt_pct=3.0, time_stop=35, skip_first=True, warmup=150)


def bar_end(hour):
    """봉이 끝나는 시각 (시, 분)"""
    return LAST_BAR_END if hour == BAR_HOURS[-1] else (hour + 1, 0)


def signal(rec, today, k, p=DEFAULT):
    """오늘 k번째 1시간봉(0=09시)이 마감됐을 때 매수 신호인지.

    rec  : 감시목록의 종목 항목 (daily_ok, hist_h, hist_v, cloud[[A,B]...], n_hist)
    today: 오늘 완성된 1시간봉 목록 [{hour,o,h,l,c,v}, ...] (k번째까지 들어 있어야 함)
    반환 : (True/False, 신호봉 종가, 손절가, 사유 문자열)
    """
    if not rec.get("daily_ok"):
        return False, None, None, "일봉 조건 미통과"
    bar = today[k]
    if p["skip_first"] and bar["hour"] == 9:
        return False, None, None, "09시 봉 제외"
    if rec.get("n_hist", 0) + k < p["warmup"]:
        return False, None, None, "데이터 부족"
    hs = list(rec["hist_h"]) + [b["h"] for b in today[:k]]
    vs = list(rec["hist_v"]) + [b["v"] for b in today[:k]]
    n = p["brk_n"]
    if len(hs) < n or len(vs) < 20:
        return False, None, None, "직전 봉 부족"
    prior_hi = max(hs[-n:])
    vol20 = sum(vs[-20:]) / 20.0
    if k >= len(rec["cloud"]):
        return False, None, None, "구름 값 없음"
    a, b = rec["cloud"][k]
    c = bar["c"]
    if a is None or b is None:
        return False, None, None, "구름 값 없음"
    top = max(a, b)
    why = []
    if not a > b:
        why.append("음운")
    if not c > prior_hi:
        why.append(f"20봉 고가 {prior_hi:,.0f} 미돌파")
    if not c > top:
        why.append("구름 아래")
    if not (p["brk_vol"] <= 0 or bar["v"] > vol20 * p["brk_vol"]):
        why.append(f"거래량 {bar['v'] / vol20 if vol20 else 0:.1f}배")
    if why:
        return False, c, None, " · ".join(why)
    stop = c * (1 - p["max_stop"] / 100)
    return True, c, stop, f"돌파 {c:,.0f} > 20봉 고가 {prior_hi:,.0f} · 구름 위 · 거래량 {bar['v'] / vol20:.1f}배"


def target_of(d60, entry, p=DEFAULT):
    """일봉 60일선(전날 값)이 진입가 +3% 를 넘을 때만 목표로 인정"""
    if d60 and entry and d60 > entry * (1 + p["min_tgt_pct"] / 100):
        return d60
    return None


def time_stop_due(bars_since_signal, close, entry, p=DEFAULT):
    """신호봉 뒤 35봉째 이후 봉 종가가 진입가 +0.5% 미만 → 다음 봉 시가에 매도"""
    return p["time_stop"] > 0 and bars_since_signal >= p["time_stop"] and close < entry * 1.005


def hourly_from_minutes(rows, day):
    """1분봉 목록 → 1시간봉. rows: [{t:'HHMMSS', o,h,l,c,v}] (오늘 것). 15:20 이후(동시호가)는 뺌."""
    out = {}
    for r in sorted(rows, key=lambda x: x["t"]):
        hh, mm = int(r["t"][:2]), int(r["t"][2:4])
        if hh < 9 or (hh, mm) >= LAST_BAR_END:
            continue
        hour = min(hh, BAR_HOURS[-1])
        b = out.get(hour)
        if b is None:
            out[hour] = dict(hour=hour, o=r["o"], h=r["h"], l=r["l"], c=r["c"], v=r["v"], last=r["t"])
        else:
            b["h"] = max(b["h"], r["h"])
            b["l"] = min(b["l"], r["l"])
            b["c"] = r["c"]
            b["v"] += r["v"]
            b["last"] = r["t"]
    return [out[h] for h in BAR_HOURS if h in out]
