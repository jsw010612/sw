"""메인2 — 1시간봉 돌파 단타 (기존 바닥매수 전략과 별도)

규칙: scalp_bt/engine.py 의 "★ 메인2" 와 같음 (판단 계산은 main2_core.py)
자금: 계좌 평가금액 × budget (기본 25%) 를 max_pos(5)등분 → 종목당 5%
기록: data/main2.json (상태) · data/main2_trades.csv (거래) · data/main2_log.txt · 알림 제목은 [메인2]

명령 (main.py 를 통해):  python3 main.py main2 <작업>
  bar     1시간봉 마감 직후 (10:00~14:00 정각, 15:20) — 오늘 봉 모으기 · 시간손절 · 매수 신호
  open    09:00 — 어제 14시 봉 신호 매수 · 시간손절 매도 (다음 봉 = 오늘 시가)
  watch   장중 매분 — 보유 종목 손절(신호봉 종가 −5%) · 목표(일봉 60일선, 진입가 +3% 넘을 때만)
  after   15:50 — 오늘 요약 알림
  status  상태 보기 · test 종목코드  오늘 1시간봉과 신호 판단을 화면에 출력 (주문 안 함)
"""
import csv
import json
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

import main2_core as C
import store

DATA = store.DATA
STATE = DATA / "main2.json"
WATCH = DATA / "main2_watch.json"
TRADES = DATA / "main2_trades.csv"
LOGF = DATA / "main2_log.txt"
DEF = dict(enabled=False, dry_run=True, budget=0.25, max_pos=5, max_order_krw=5_000_000,
           watch_url="https://raw.githubusercontent.com/jsw010612/sw/main/state/main2_watch.json")


# ---------------------------------------------------------------- 기본
def conf(cfg):
    return dict(DEF, **(cfg.get("main2") or {}))


def log(*a):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def notify(title, msg, cfg):
    log(f"[알림] {title} | {msg}")
    store.notify("[메인2] " + title, msg, cfg)


def load():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"positions": {}, "queue": [], "today": {}, "realized": 0.0, "history": [], "alerts": {}}


def save(s):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(STATE)


def trade_row(**r):
    new = not TRADES.exists()
    keys = ["신호봉", "종목", "이름", "진입시각", "진입가", "수량", "청산시각", "청산가", "수익률%", "손익원", "사유", "보유봉", "모드"]
    with open(TRADES, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(r)


def today_str():
    return datetime.now().strftime("%Y-%m-%d")


def once(s, key):
    """하루 한 번만 알릴 때"""
    k = f"{today_str()}:{key}"
    if k in s["alerts"]:
        return False
    s["alerts"] = {x: 1 for x in s["alerts"] if x.startswith(today_str())}
    s["alerts"][k] = 1
    return True


def open_day(api):
    """휴장일 조회는 하루 한 번만 (증권사 API 호출 한도 아끼기)"""
    f = DATA / "open_day.json"
    try:
        d = json.loads(f.read_text())
        if d.get("date") == today_str():
            return d["open"]
    except Exception:
        pass
    ok = api.is_open_day()
    f.write_text(json.dumps({"date": today_str(), "open": ok}))
    return ok


def get_watch(cfg, s):
    """오늘 날짜 감시목록 (GitHub 16:40 작업이 만든 것). 오늘 것이 아니면 None"""
    w = None
    try:
        if WATCH.exists():
            w = json.loads(WATCH.read_text(encoding="utf-8"))
        if not w or w.get("for_date") != today_str():
            r = requests.get(conf(cfg)["watch_url"], timeout=20)
            if r.status_code == 200:
                w = r.json()
                WATCH.write_text(json.dumps(w, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        log("감시목록 받기 실패", repr(e))
    if not w or w.get("for_date") != today_str():
        if once(s, "watch_stale"):
            notify("⚠ 감시목록이 오늘 것이 아님",
                   f"받은 목록 날짜 {w.get('for_date') if w else '-'} — 오늘은 새 매수 안 함 (보유 종목 관리는 계속). "
                   "GitHub Actions '단타 백테스트' 평일 16:40 실행을 확인하세요", cfg)
        return w if w else None, False
    return w, True


def main_held():
    """기존 바닥매수 전략이 들고 있거나 살 예정인 종목 (메인2는 건너뜀)"""
    try:
        st = store.load()
        return {c for c, p in st.get("positions", {}).items()
                if p.get("status") in ("pending_buy", "holding", "out", "deferred")} | {q["code"] for q in st.get("queue", [])}
    except Exception:
        return set()


# ---------------------------------------------------------------- 1시간봉 모으기
def _fetch_hour(api, code, hour, label_end):
    """그 시각 1시간봉에 들어갈 1분봉 (증권사 API 한 번에 30분씩)"""
    if hour == C.BAR_HOURS[-1]:
        ends = ["152000", "145000", "142000", "140000"]
    else:
        ends = [f"{hour + 1:02d}0000", f"{hour:02d}3000", f"{hour:02d}0000"]
    rows = {}
    for u in ends:
        for r in api.minute_bars(code, u):
            rows[r["t"]] = r
    out = []
    for r in rows.values():
        t = r["t"]
        if label_end:                       # 시각이 '그 1분이 끝난 때'로 찍히는 경우 → 1분 앞당김
            dt = datetime.strptime(t, "%H%M%S") - timedelta(minutes=1)
            r = dict(r, t=dt.strftime("%H%M%S"))
        out.append(r)
    return out


def collect(api, s, codes, upto_hour):
    """오늘 09시~upto_hour 봉 중 아직 없는 것을 채움. s['today']['bars'][code][hour]"""
    td = s["today"]
    if td.get("date") != today_str():
        s["today"] = td = {"date": today_str(), "bars": {}, "label_end": None}
    for code in codes:
        have = td["bars"].setdefault(code, {})
        for hour in C.BAR_HOURS:
            if hour > upto_hour or str(hour) in have:
                continue
            try:
                if td["label_end"] is None and hour == 9:
                    first = api.minute_bars(code, "090500")
                    ts = [r["t"] for r in first]
                    if ts:
                        td["label_end"] = "090000" not in ts and "090100" in ts
                        log(f"1분봉 시각 표기: {'끝 시각' if td['label_end'] else '시작 시각'} (예: {ts[:3]})")
                rows = _fetch_hour(api, code, hour, bool(td["label_end"]))
                bars = C.hourly_from_minutes(rows, today_str())
                b = next((x for x in bars if x["hour"] == hour), None)
                if b:
                    have[str(hour)] = b
            except Exception as e:
                log("1분봉 실패", code, hour, repr(e))


def today_bars(s, code):
    have = s["today"].get("bars", {}).get(code, {})
    out = []
    for h in C.BAR_HOURS:
        if str(h) not in have:
            break                       # 중간 봉이 비면 그 뒤는 판단 안 함 (엔진은 봉 순서로 계산)
        out.append(have[str(h)])
    return out


# ---------------------------------------------------------------- 주문
def account(api):
    holds, acc = api.balance()
    return holds, acc


def ensure_cash(api, cfg, need, s):
    """현금 부족하면 파킹 ETF 를 시장가로 팔아 마련 (장중엔 바로 체결 → 바로 매수 가능)"""
    import main as M
    holds, acc = account(api)
    cash = acc["d2_cash"]
    if cash >= need:
        return True
    pk = M.park(cfg)
    if not pk:
        return False
    q, sellable, px = M.park_held(cfg, holds)
    if not sellable or not px:
        return False
    sq = min(sellable, math.ceil((need - cash) * 1.01 / px))
    try:
        api.order("sell", pk["code"], sq, None)
        log(f"파킹 {sq}주 시장가 매도 → 메인2 매수 자금")
    except Exception as e:
        notify("파킹 매도 실패", repr(e), cfg)
        return False
    time.sleep(3)
    _, acc = account(api)
    return acc["d2_cash"] >= need * 0.98


def fill_qty(api, code, before):
    holds, _ = account(api)
    h = holds.get(code)
    return (h["qty"] if h else 0) - before, (h["avg"] if h else 0)


def buy(api, cfg, s, code, name, sig, why):
    """sig: dict(sig_time, sig_close, stop). 시장가로 사고 체결 확인"""
    c2 = conf(cfg)
    holds, acc = account(api) if not c2["dry_run"] else ({}, None)
    p = api.price(code)
    px = p["price"] or sig["sig_close"]
    if p.get("halt"):
        log("거래정지 — 건너뜀", name)
        return None
    total = acc["total"] if acc else _equity_guess(api, cfg)
    alloc = min(total * c2["budget"] / c2["max_pos"], c2["max_order_krw"])
    qty = math.floor(alloc / px)
    if qty <= 0:
        log("금액 부족 — 건너뜀", name, round(alloc))
        return None
    if c2["dry_run"]:
        entry, got = px, qty
    else:
        if not ensure_cash(api, cfg, qty * px * 1.01, s):
            notify("매수 건너뜀", f"{name} 현금 부족 (필요 {qty * px:,.0f}원)", cfg)
            return None
        before = holds.get(code, {}).get("qty", 0)
        try:
            res = api.order("buy", code, qty, None)
        except Exception as e:
            notify("주문 실패", f"{name} 매수 {qty}주 — {e}", cfg)
            return None
        got, entry = 0, 0
        for _ in range(5):
            time.sleep(2)
            got, entry = fill_qty(api, code, before)
            if got >= qty:
                break
        if got < qty:
            try:
                api.cancel(res["odno"], res["org"])
            except Exception:
                pass
            got, entry = fill_qty(api, code, before)
        if got <= 0:
            notify("매수 안 됨", f"{name} 체결 없음", cfg)
            return None
    pos = dict(code=code, name=name, qty=got, entry=entry, entry_time=datetime.now().strftime("%Y-%m-%d %H:%M"),
               sig_time=sig["sig_time"], sig_close=sig["sig_close"], stop=sig["stop"], bars=0,
               d60=sig.get("d60"), dry=c2["dry_run"])
    s["positions"][code] = pos
    tg = C.target_of(pos["d60"], entry)
    notify("매수", f"{name} {got}주 @ {entry:,.0f} ({got * entry:,.0f}원){' [기록모드]' if c2['dry_run'] else ''}\n"
           f"손절 {pos['stop']:,.0f} ({pos['stop'] / entry - 1:+.1%}) · 목표 {('%s' % f'{tg:,.0f}') if tg else '없음(60일선이 +3% 미만)'}"
           f" · 시간손절 {C.DEFAULT['time_stop']}봉\n{why}", cfg)
    return pos


def _equity_guess(api, cfg):
    try:
        return api.balance()[1]["total"]
    except Exception:
        return 0


def sell(api, cfg, s, pos, reason, px_hint=None):
    c2 = conf(cfg)
    code = pos["code"]
    if pos.get("dry") or c2["dry_run"]:
        px = px_hint or api.price(code)["price"]
    else:
        holds, _ = account(api)
        h = holds.get(code)
        qty = min(pos["qty"], h["sellable"] if h else 0)
        if qty <= 0:
            notify("⚠ 매도할 수량 없음", f"{pos['name']} — 계좌에 없음 (직접 팔았거나 오류). 기록에서 뺌", cfg)
            s["positions"].pop(code, None)
            return
        try:
            api.order("sell", code, qty, None)
        except Exception as e:
            notify("매도 주문 실패", f"{pos['name']} {reason} — {e} (다음 확인 때 다시)", cfg)
            return
        time.sleep(2)
        px = None
        try:
            fs = [f for f in api.today_fills() if f["code"] == code and f["side"] == "sell"]
            if fs:
                q = sum(f["qty"] for f in fs[-3:])
                px = sum(f["qty"] * f["price"] for f in fs[-3:]) / q if q else None
        except Exception:
            pass
        px = px or px_hint or api.price(code)["price"]
    net = (px * (1 - 0.00015 - 0.0020)) / (pos["entry"] * (1 + 0.00015)) - 1     # 수수료·세금 반영
    won = pos["qty"] * pos["entry"] * net
    s["realized"] = s.get("realized", 0.0) + won
    pos.update(exit=px, exit_time=datetime.now().strftime("%Y-%m-%d %H:%M"), reason=reason, pnl=net, won=won)
    s["history"] = (s.get("history", []) + [pos])[-300:]
    s["positions"].pop(code, None)
    trade_row(신호봉=pos["sig_time"], 종목=code, 이름=pos["name"], 진입시각=pos["entry_time"], 진입가=round(pos["entry"]),
              수량=pos["qty"], 청산시각=pos["exit_time"], 청산가=round(px), **{"수익률%": round(net * 100, 2)},
              손익원=round(won), 사유=reason, 보유봉=pos.get("bars", 0), 모드="기록" if pos.get("dry") else "실전")
    notify("매도", f"{pos['name']} {reason} @ {px:,.0f} · {net:+.2%} ({won:+,.0f}원) · {pos.get('bars', 0)}봉 보유"
           f"{' [기록모드]' if pos.get('dry') else ''}", cfg)


# ---------------------------------------------------------------- 작업
def job_bar(cfg, api, s, force_hour=None):
    now = datetime.now()
    if force_hour is not None:
        hour = force_hour
    elif (now.hour, now.minute) >= C.LAST_BAR_END:
        hour = C.BAR_HOURS[-1]
    else:
        hour = now.hour - 1
    if hour not in C.BAR_HOURS:
        log("봉 마감 시각 아님", now.strftime("%H:%M"))
        return
    time.sleep(0 if force_hour is not None else 20)           # 마지막 1분봉이 확정되게 잠깐 기다림
    w, fresh = get_watch(cfg, s)
    c2 = conf(cfg)
    cand = list(w["stocks"]) if (w and fresh) else []
    held = list(s["positions"])
    collect(api, s, sorted(set(cand) | set(held)), hour)
    k = C.BAR_HOURS.index(hour)

    # 1) 보유 종목: 봉 수 세기 + 시간 손절 (다음 봉 시가에 매도 = 지금, 14시 봉이면 내일 09:00)
    for code, pos in list(s["positions"].items()):
        if pos.get("last_bar") == f"{today_str()} {hour}":
            continue
        pos["last_bar"] = f"{today_str()} {hour}"
        pos["bars"] = pos.get("bars", 0) + 1
        tb = today_bars(s, code)
        close = tb[-1]["c"] if tb and tb[-1]["hour"] == hour else api.price(code)["price"]
        if C.time_stop_due(pos["bars"], close, pos["entry"]):
            if hour == C.BAR_HOURS[-1]:
                pos["sell_at_open"] = "시간손절"
                log("시간손절 — 내일 09:00 매도", pos["name"])
            else:
                sell(api, cfg, s, pos, "시간손절")          # 지금 가격 = 다음 봉 시가

    # 2) 매수 신호
    if not cand:
        return
    if (now - now.replace(hour=C.bar_end(hour)[0], minute=C.bar_end(hour)[1], second=0)).total_seconds() > 900 and force_hour is None:
        log("봉 마감 15분 넘게 지남 — 이번 봉 신호는 건너뜀")
        return
    skip = main_held() | set(s["positions"]) | {q["code"] for q in s.get("queue", [])}
    hits = []
    for code in cand:
        rec = w["stocks"][code]
        tb = today_bars(s, code)
        if len(tb) != k + 1:
            continue
        ok, c, stop, why = C.signal(rec, tb, k)
        if ok:
            hits.append((rec.get("value", 0), code, rec, c, stop, why))
    if not hits:
        log(f"{hour}시 봉 신호 없음 (감시 {len(cand)}종목)")
        return
    hits.sort(reverse=True)                                    # 거래대금 큰 종목부터
    slots = c2["max_pos"] - len(s["positions"]) - len(s.get("queue", []))
    for _, code, rec, c, stop, why in hits:
        name = rec.get("name", code)
        if code in skip:
            log("건너뜀 (기존 전략 보유 또는 이미 보유)", name)
            continue
        if slots <= 0:
            notify("자리 없음", f"{name} 신호 ({why}) — 최대 {c2['max_pos']}종목 꽉 참", cfg)
            continue
        if stopped_cfg(cfg):
            notify("정지 상태", f"{name} 신호 무시 (STOP 파일 또는 enabled=false)", cfg)
            continue
        sig = dict(sig_time=f"{today_str()} {hour:02d}:00", sig_close=c, stop=stop, d60=w.get("d60", {}).get(code))
        if hour == C.BAR_HOURS[-1]:
            s.setdefault("queue", []).append(dict(code=code, name=name, why=why, **sig))
            notify("내일 시가 매수 예정", f"{name} — {why}", cfg)
        else:
            buy(api, cfg, s, code, name, sig, why)
        slots -= 1


def stopped_cfg(cfg):
    import main as M
    return M.stopped(cfg) or not conf(cfg)["enabled"]


def job_open(cfg, api, s):
    """09:00 — 어제 14시 봉 신호 매수 / 시간손절 매도 (다음 봉 = 오늘 시가)"""
    time.sleep(20)
    for code, pos in list(s["positions"].items()):
        if pos.get("sell_at_open"):
            sell(api, cfg, s, pos, pos.pop("sell_at_open"))
    q, s["queue"] = s.get("queue", []), []
    w, _ = get_watch(cfg, s)
    for x in q:
        if x["code"] in main_held() or x["code"] in s["positions"]:
            continue
        if w:
            x["d60"] = w.get("d60", {}).get(x["code"], x.get("d60"))
        buy(api, cfg, s, x["code"], x["name"], x, x.get("why", ""))


def job_watch(cfg, api, s):
    """장중 매분: 손절(신호봉 종가 −5%) · 목표(일봉 60일선 > 진입가 +3%)"""
    now = datetime.now()
    if not s["positions"] or not ((9, 1) <= (now.hour, now.minute) < C.LAST_BAR_END):
        return
    w = None
    try:
        w = json.loads(WATCH.read_text(encoding="utf-8")) if WATCH.exists() else None
    except Exception:
        pass
    for code, pos in list(s["positions"].items()):
        if pos.get("sell_at_open"):
            continue
        if w and w.get("for_date") == today_str() and code in w.get("d60", {}):
            pos["d60"] = w["d60"][code]
        lo = hi = first_o = None
        try:
            rows = api.minute_bars(code, now.strftime("%H%M%S"))
            seen = pos.get("seen_t", "")
            seen = seen[11:] if seen[:10] == today_str() else ""        # 날짜가 바뀌면 처음부터
            new = [r for r in rows if r["t"] > seen and (pos["entry_time"][:10] != today_str() or r["t"] >= pos["entry_time"][11:].replace(":", "") + "00")]
            if new:
                lo, hi, first_o = min(r["l"] for r in new), max(r["h"] for r in new), new[0]["o"]
                pos["seen_t"] = f"{today_str()} {new[-1]['t']}"
            px = rows[-1]["c"] if rows else api.price(code)["price"]
        except Exception as e:
            log("시세 실패", code, repr(e))
            continue
        lo = min(lo, px) if lo else px
        hi = max(hi, px) if hi else px
        ref = first_o if first_o else px          # 기록모드 체결가: 엔진처럼 '시가가 이미 넘었으면 시가, 아니면 그 가격'
        if lo <= pos["stop"]:
            sell(api, cfg, s, pos, "손절", min(ref, pos["stop"]) if pos.get("dry") else px)
            continue
        tg = C.target_of(pos.get("d60"), pos["entry"])
        if tg and hi >= tg:
            sell(api, cfg, s, pos, "목표(일봉60선)", max(ref, tg) if pos.get("dry") else px)


def job_after(cfg, api, s):
    rows = []
    for p in s["positions"].values():
        try:
            px = api.price(p["code"])["price"]
        except Exception:
            px = p["entry"]
        rows.append(f"· {p['name']} {px / p['entry'] - 1:+.1%} ({(px - p['entry']) * p['qty']:+,.0f}원) {p.get('bars', 0)}봉째 · 손절 {p['stop']:,.0f}"
                    f"{' · 내일 시가 매도(시간손절)' if p.get('sell_at_open') else ''}")
    done = [h for h in s.get("history", []) if str(h.get("exit_time", "")).startswith(today_str())]
    lines = [f"{'🔴' if h['pnl'] < 0 else '🟢'} {h['name']} {h['reason']} {h['pnl']:+.2%} ({h['won']:+,.0f}원)" for h in done]
    hist = s.get("history", [])
    n = len(hist)
    win = sum(h["pnl"] > 0 for h in hist) / n if n else 0
    q = s.get("queue", [])
    body = (f"보유 {len(s['positions'])}/{conf(cfg)['max_pos']} · 누적 실현 {s.get('realized', 0):+,.0f}원 · 거래 {n}건 승률 {win:.0%}"
            f"{' · [기록모드]' if conf(cfg)['dry_run'] else ''}")
    body += "".join("\n" + x for x in lines)
    if rows:
        body += "\n[보유]\n" + "\n".join(rows)
    if q:
        body += "\n[내일 시가 매수] " + ", ".join(x["name"] for x in q)
    notify("오늘 마감", body, cfg)


def job_status(cfg, s):
    print(json.dumps({k: s[k] for k in ("positions", "queue", "realized")}, ensure_ascii=False, indent=1, default=str))
    print("설정:", conf(cfg))


def job_test(cfg, api, s, code):
    """오늘 1시간봉을 증권사 1분봉으로 만들어 보여주고 신호 판단까지 (주문 안 함)"""
    w, fresh = get_watch(cfg, s)
    now = datetime.now()
    upto = C.BAR_HOURS[-1] if (now.hour, now.minute) >= C.LAST_BAR_END else now.hour - 1
    t = {"date": today_str(), "bars": {}, "label_end": None}
    s2 = dict(s, today=t)
    collect(api, s2, [code], upto)
    print("1분봉 시각 표기:", "끝 시각" if t["label_end"] else "시작 시각")
    rec = (w or {}).get("stocks", {}).get(code)
    print("감시목록:", (w or {}).get("for_date"), "· 이 종목", "있음 (일봉 조건 통과)" if rec else "없음 (일봉 조건 미통과 또는 목록 밖)")
    print("일봉 60일선(목표 기준):", (w or {}).get("d60", {}).get(code))
    tb = today_bars(s2, code)
    for k, b in enumerate(tb):
        line = f"  {b['hour']:02d}시 시{b['o']:,.0f} 고{b['h']:,.0f} 저{b['l']:,.0f} 종{b['c']:,.0f} 량{b['v']:,.0f}"
        if rec:
            ok, c, stop, why = C.signal(rec, tb, k)
            line += f"  → {'★매수 신호' if ok else '신호 아님'}: {why}"
        print(line)


def _lock(wait):
    """작업끼리 상태 파일을 동시에 덮어쓰지 않게 (매분 감시와 정각 봉 판단이 겹칠 때)"""
    import fcntl
    f = open(DATA / "main2.lock", "w")
    end = time.time() + wait
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.time() > end:
                f.close()
                return None
            time.sleep(1)


def cli(argv, cfg):
    sub = argv[0] if argv else "status"
    lk = _lock(45 if sub == "watch" else 240) if sub not in ("status", "test") else True
    if lk is None:
        log(f"{sub}: 다른 작업이 실행 중이라 이번엔 건너뜀")
        return 0
    s = load()
    if sub == "status":
        job_status(cfg, s)
        return 0
    c2 = conf(cfg)
    if sub != "test" and not c2["enabled"]:
        return 0
    from main import broker
    api = broker(cfg)
    try:
        if sub == "test":
            job_test(cfg, api, s, argv[1] if len(argv) > 1 else "005930")
            return 0
        if not open_day(api):
            return 0
        fn = {"bar": lambda: job_bar(cfg, api, s, int(argv[1]) if len(argv) > 1 else None),
              "open": lambda: job_open(cfg, api, s), "watch": lambda: job_watch(cfg, api, s),
              "after": lambda: job_after(cfg, api, s)}.get(sub)
        if not fn:
            print(__doc__)
            return 1
        fn()
    except Exception as e:
        import traceback
        log(traceback.format_exc())
        notify("오류", f"{sub}: {e!r}", cfg)
        return 1
    finally:
        save(s)
    return 0
