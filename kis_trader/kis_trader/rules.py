"""
매매 규칙 (백테스트에서 검증한 최종 규칙과 똑같이) — 증권사와 상관없는 순수 계산만 있음
하루 한 번, 장 마감 동시호가 직전(15:20) 가격을 그날 종가로 보고 판단함

포지션 상태
  holding : 들고 있음
  out     : 손절 뒤 재매수 기다리는 중 (돈은 이미 현금)
  closed  : 끝
"""


def sma(xs, n):
    return sum(xs[-n:]) / n if len(xs) >= n else None


def indicators(closes, vols):
    """closes·vols: 오늘 포함, 오래된 것 → 최근"""
    return dict(ma5=sma(closes, 5), ma20=sma(closes, 20), ma120=sma(closes, 120),
                ma5_y=sma(closes[:-1], 5), ma20_y=sma(closes[:-1], 20),
                vma20=sma(vols[:-1], 20))


def sizing(equity, entry_est, stop, val20_krw, cfg):
    """첫 매수 금액: 손절 시 계좌 1% 손실, 최대 7%, 거래대금 5% 이내"""
    b = cfg["buy"]
    dist = max(1 - stop / entry_est, 0.02)
    amt = equity * min(b["max_weight"], b["risk_per_trade"] / dist)
    if val20_krw and val20_krw > 0:
        amt = min(amt, b["liquidity_cap"] * val20_krw)
    return amt


def initial_stop(l5p, entry, cfg):
    m = cfg["stop"]["min_stop"]
    return min(l5p, entry * (1 - m)) if m else l5p


def arm_level(levels, entry):
    """저항선(주60·주120·월60·월120선 중 매수가 +10% 위 가장 가까운 것, 없으면 +50%)"""
    ups = [v for v in levels if v and v >= entry * 1.1]
    return min(min(ups), entry * 1.5) if ups else entry * 1.5


def on_fill(pos, avg_price, cfg):
    """처음 매수 체결됐을 때 기준값 세팅"""
    e = avg_price
    pos.update(status="holding", entry0=e, entry=e, stop=initial_stop(pos["l5p"], e, cfg), peak=e,
               arm=arm_level(pos.get("levels", []), e), armed=False, be=False, added=False, add_skipped=False,
               used_reentry=False, days=0)


def decide(pos, bar, ind, cfg):
    """
    오늘 할 일 결정 + 포지션 기준값(고점·저항 도달 등) 갱신
    bar: open/high/low/close/volume (close = 15:20 가격)
    반환: dict(act=none|sell|add|reenter|close, reason, mult)
    """
    c, h, lo, v = bar["close"], bar["high"], bar["low"], bar["volume"]
    S, P, X = cfg["stop"], cfg["pyramid"], cfg["sell"]

    # ---- 손절 뒤 재매수 대기 ----
    if pos["status"] == "out":
        pos["out_days"] += 1
        pos["lo_out"] = min(pos["lo_out"], lo)
        if pos["out_days"] <= S["reentry_days"]:
            if c > pos["stop"] and ind["vma20"] and v >= ind["vma20"]:
                return dict(act="reenter", reason="손절선 위로 회복 + 거래량")
            return dict(act="none", reason=f"재매수 대기 {pos['out_days']}/{S['reentry_days']}일")
        return dict(act="close", reason="재매수 기간 끝")

    if pos["status"] != "holding":
        return dict(act="none", reason="")

    e0 = pos["entry0"]
    act = dict(act="none", reason="")
    # ---- 불타기 (어제까지 고점 기준) ----
    if (P["enabled"] and not pos["added"] and not pos["add_skipped"] and not pos["used_reentry"] and pos["days"] >= 1
            and pos["peak"] >= e0 * (1 + P["min_gain"])
            and None not in (ind["ma5"], ind["ma20"], ind["ma5_y"], ind["ma20_y"])
            and ind["ma5"] > ind["ma20"] and ind["ma5_y"] <= ind["ma20_y"]
            and c >= pos["peak"] * P["near_peak"]):
        above120 = ind["ma120"] is not None and c > ind["ma120"]
        score = int(bool(pos.get("hiscore"))) + int(not above120)
        act = dict(act="add", reason=f"불타기 (점수 {score})", mult=P["multiples"][score])

    # ---- 기준값 갱신 ----
    pos["peak"] = max(pos["peak"], h)
    if not pos["armed"] and h >= pos["arm"]:
        pos["armed"] = True
    if pos["peak"] >= pos["entry"] * X["breakeven_at"]:
        pos["be"] = True
    stop_after = max(pos["stop"], c * P["new_stop"]) if act["act"] == "add" else pos["stop"]

    # ---- 매도 ----
    why = None
    if c < stop_after:
        why = "손절"
    elif pos["be"] and c < pos["entry"] and not (pos["added"] or act["act"] == "add"):
        why = "본전"
    elif pos["days"] >= X["time_stop_days"] and pos["peak"] < e0 * X["time_stop_gain"] and not pos["used_reentry"]:
        why = "시간 손절"
    elif pos["armed"] and c < pos["peak"] * X["trail"]:
        why = "트레일링"
    elif pos["days"] >= X["max_hold_days"]:
        why = "보유 기간 끝"
    if why:
        # 불타기 조건과 매도가 같은 날이면 매도가 우선 (백테스트: 불타기 후 바로 손절과 같음)
        return dict(act="sell", reason=why)
    return act


def after_add(pos, price, cfg):
    pos["added"] = True
    pos["stop"] = max(pos["stop"], price * cfg["pyramid"]["new_stop"])


def after_sell(pos, reason, value, cfg):
    """매도 체결 뒤: 손절이고 재매수 조건 되면 out, 아니면 closed"""
    S = cfg["stop"]
    if (reason == "손절" and S["reentry_days"] > 0 and not pos["used_reentry"] and not pos["added"]):
        pos.update(status="out", out_days=0, lo_out=pos.get("today_low", pos["stop"]), out_value=value)
    else:
        pos["status"] = "closed"


def after_reenter(pos, price, cfg):
    pos.update(status="holding", entry=price, stop=pos["lo_out"] * cfg["stop"]["reentry_stop_pad"], peak=price,
               armed=False, be=False, used_reentry=True, arm=max(pos["arm"], price * 1.1))
