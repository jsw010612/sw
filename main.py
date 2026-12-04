"""
자동매매 실행 — 하루 5번 정해진 시간에 실행 (cron / 작업 스케줄러)

  python main.py evening   18:30  스캐너 신호 받아서 내일 살 목록 만들기
  python main.py morning   08:40  장전 동시호가에 매수 주문 (전일 종가 +5% 지정가)
  python main.py open      09:05  안 사진 매수 주문 취소 · 체결된 것 기준값 세팅
  python main.py close     15:22  종가 동시호가: 손절·트레일링 매도 / 불타기 / 재매수 주문
  python main.py after     15:45  체결 확인 · 상태 정리 · 하루 요약 알림
  python main.py status           지금 상태 보기 (언제든)
  python main.py check            연결 점검 (키·계좌·시세 — 주문 안 냄)
  python main.py adjust 코드 비율  분할·병합 뒤 기준가격 조정 (예: 5분할이면 0.2) + 정지 해제
  python main.py unfreeze 코드     가격 조정 없이 정지만 해제
  python main.py publish          폰 위젯용 상태 올리기 (cron 으로 2시간마다)
  python main.py resume           점검 기준에 걸려 멈춘 신규 매수 다시 시작

옵션: --force (시간·휴장일 확인 건너뜀 — 점검용)
"""
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import yaml

import rules
import store
from store import log, notify

ROOT = Path(__file__).resolve().parent


def load_env():
    f = ROOT / ".env"
    if f.exists():
        import os
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def stopped(cfg):
    return (not cfg.get("enabled", True)) or (ROOT / "STOP").exists()


def broker(cfg):
    from kis import KIS
    api = cfg.get("api", {})
    return KIS(cfg["mode"], api.get("sleep_real") if cfg["mode"] == "real" else api.get("sleep_demo"))


# ---------------------------------------------------------------- 파킹 ETF (노는 현금 운용)
def park(cfg):
    """파킹 설정 (꺼져 있거나 기록모드면 None) — 실전에서만 실제로 사고팜"""
    pk = cfg.get("parking") or {}
    if not pk.get("enabled") or cfg.get("dry_run"):
        return None
    return dict(dict(code="357870", name="TIGER CD금리", reserve=0.25, min_trade_krw=300000), **pk)


def park_held(cfg, holds):
    pk = park(cfg)
    h = (holds or {}).get(pk["code"]) if pk else None
    return (h["qty"], h.get("sellable", h["qty"]), h["price"]) if h else (0, 0, 0)


def park_value(cfg, holds):
    q, _, px = park_held(cfg, holds or {})
    return q * px


def park_gain(cfg, holds):
    """파킹 ETF 평가손익 (원, %) — 증권사 잔고의 평균단가 기준"""
    pk = park(cfg)
    h = (holds or {}).get(pk["code"]) if pk else None
    if not h or not h.get("avg"):
        return 0.0, 0.0
    cost = h["qty"] * h["avg"]
    return h["qty"] * h["price"] - cost, (h["price"] / h["avg"] - 1) * 100


# ---------------------------------------------------------------- 주문 (dry_run 이면 기록만)
def place(api, cfg, st, side, pos, qty, price, reason):
    amt = qty * (price or pos.get("last_price", 0))
    row = dict(mode=cfg["mode"], code=pos["code"], name=pos["name"], side=side, qty=qty, price=price or "시장가",
               amount=round(amt), reason=reason, dry_run=cfg["dry_run"])
    if qty <= 0:
        return None
    is_park = bool(park(cfg)) and pos["code"] == park(cfg)["code"]
    if side == "buy" and not is_park:
        if amt > cfg["safety"]["max_order_krw"] * 1.001:
            log("안전장치: 주문 한 건 한도 초과로 안 냄", pos["code"], amt)
            return None
        today = datetime.now().strftime("%Y-%m-%d")
        used = sum(o["amount"] for o in st["orders"] if o["date"] == today and o["side"] == "buy")
        if used + amt > cfg["safety"]["max_daily_buy_krw"]:
            log("안전장치: 하루 매수 한도 초과로 안 냄", pos["code"], used, amt)
            return None
    if cfg["dry_run"]:
        res = {"odno": "DRY", "org": ""}
    else:
        try:
            res = api.order(side, pos["code"], qty, price)
        except Exception as e:
            notify("주문 실패", f"{pos['name']} {side} {qty}주 — {e}", cfg)
            return None
    st["orders"].append(dict(date=datetime.now().strftime("%Y-%m-%d"), side=side, code=pos["code"], qty=qty,
                             price=price, amount=0 if is_park else round(amt), odno=res["odno"], org=res["org"], reason=reason))
    store.trade_log(odno=res["odno"], **row)
    log(f"주문 {side} {pos['name']}({pos['code']}) {qty}주 @ {price or '시장가'} — {reason}{' [dry_run]' if cfg['dry_run'] else ''}")
    return res


def bar_and_ind(api, code):
    """오늘 15:20 가격을 종가로 본 일봉 + 이평선"""
    p = api.price(code)
    hist = api.daily(code, 150)
    today = datetime.now().strftime("%Y%m%d")
    hist = [x for x in hist if x["date"] != today]
    bar = dict(open=p["open"], high=p["high"], low=p["low"], close=p["price"], volume=p["volume"])
    bar["locks"] = [x["date"] for x in hist[-3:] if x.get("lock", "00") not in ("00", "")]
    closes = [x["close"] for x in hist] + [bar["close"]]
    vols = [x["volume"] for x in hist] + [bar["volume"]]
    ind = rules.indicators(closes, vols)
    last20 = hist[-20:]
    ind["val20"] = sum(x["close"] * x["volume"] for x in last20) / len(last20) if last20 else 0
    return bar, ind, p


# ---------------------------------------------------------------- 작업들
def job_evening(cfg, st, api):
    src = cfg["signals_url"]
    try:
        if src.startswith("http"):
            data = requests.get(src, timeout=20).json()
        else:
            import json
            data = json.loads(Path(src).read_text(encoding="utf-8"))
    except Exception as e:
        notify("신호 받기 실패", repr(e), cfg)
        return
    sigs = data.get("signals", [])
    upd = str(data.get("updated", ""))[:10]
    if upd != datetime.now().strftime("%Y-%m-%d"):
        notify("⚠ 신호 파일이 오늘 것이 아님", f"마지막 업데이트 {data.get('updated')} — GitHub Actions '자동매매 신호' 실행 결과를 확인하세요", cfg)
    latest = max((s["date"] for s in sigs), default=None)
    active = {c for c, p in st["positions"].items() if p["status"] in ("pending_buy", "holding", "out")}
    new = [s for s in sigs if s["date"] == latest and s["code"] not in active]
    # 너무 오래된 신호는 안 삼 (스캐너가 멈췄을 때 엉뚱한 날 사는 것 방지)
    if latest and (datetime.now() - datetime.strptime(latest, "%Y-%m-%d")).days > 4:
        new = []
    st["queue"] = sorted(new, key=lambda s: -float(s.get("score", 0)))
    # 거래정지 종목은 미리 뺌 (주식병합·분할·공시 등 — 신호 가격 기준도 바뀔 수 있음)
    halted = []
    for s in list(st["queue"]):
        try:
            if api is not None and api.price(s["code"]).get("halt"):
                halted.append(s["name"]); st["queue"].remove(s)
        except Exception:
            pass
    if halted:
        notify("거래정지 종목 제외", "내일 매수에서 뺌: " + ", ".join(halted) + " (병합·분할·공시 등으로 매매 정지 중)", cfg)
    if st.get("paused") and st["queue"]:
        notify("⏸ 신규 매수 멈춤 중", f"신호 {len(st['queue'])}개 건너뜀: " + ", ".join(s["name"] for s in st["queue"])
               + f"\n이유: {st['paused']['why']} — 점검 후 'python3 main.py resume'", cfg)
        st["queue"] = []
    if st["queue"]:
        notify("내일 매수 예정", "\n".join(
            f"{s['name']} {float(s.get('score', 0)):.0f}점 · 52주 고점 대비 -{float(s.get('dd52', 0)):.0f}% · 월RSI {float(s.get('mrsi', 0)):.0f}"
            f" · 5파 깊이 {float(s.get('depth', 0)):.2f} · 손절 기준 {float(s['l5p']):,.0f}" for s in st["queue"]), cfg)
    else:
        log("새 신호 없음")


def job_morning(cfg, st, api):
    if st.get("paused"):
        st["queue"] = []
    if not st["queue"]:
        log("살 종목 없음")
        return
    holds, acc = api.balance()
    equity, cash = acc["total"], acc["d2_cash"]
    pk = park(cfg)
    pq, psell, ppx = park_held(cfg, holds)
    park_left = psell * ppx * 0.99            # 파킹을 팔아 마련할 수 있는 돈
    shortfall = 0.0
    st["deferred"] = []
    active = [p for p in st["positions"].values() if p["status"] in ("pending_buy", "holding", "out", "deferred")]
    slots = cfg["buy"]["max_positions"] - len(active)
    n = 0
    for s in st["queue"]:
        if n >= min(slots, cfg["buy"]["max_new_per_day"]):
            break
        if s["code"] in holds:
            continue
        p = api.price(s["code"])
        if p.get("halt"):
            notify("매수 건너뜀", f"{s['name']} 거래정지 중 (병합·분할·공시 등)", cfg)
            continue
        prev = p["prev_close"]
        if not prev:
            continue
        limit = rules_round(min(prev * (1 + cfg["buy"]["gap_limit"]), p["upper"] or 1e18))
        stop = rules.initial_stop(float(s["l5p"]), prev, cfg)
        if stop >= prev:
            log("손절선이 가격 위 — 건너뜀", s["name"])
            continue
        amt = rules.sizing(equity, prev, stop, float(s.get("val20", 0)) * 1e8, cfg)
        amt = min(amt, cfg["safety"]["max_order_krw"])
        fits = amt <= cash * 0.98 / (1 + cfg["buy"]["gap_limit"])
        late = False
        if not fits:
            need = amt * (1 + cfg["buy"]["gap_limit"]) - max(cash, 0)
            if pk and need <= park_left - shortfall:
                late = True                    # 현금 부족 → 파킹을 시초가에 팔고 9:05 에 삼
                shortfall += need
                cash = 0.0                     # 남은 현금은 이 종목 몫으로 씀
            else:
                amt = min(amt, max(cash, 0) * 0.98 / (1 + cfg["buy"]["gap_limit"]))
        qty = math.floor(amt / prev)       # 수량은 전일 종가 기준 (시가가 최대 5% 높아도 살 현금은 남겨둠)
        if amt < cfg["buy"]["min_order_krw"] or qty <= 0:
            log("금액 부족 — 건너뜀", s["name"], round(amt))
            continue
        pos = dict(code=s["code"], name=s["name"], status="pending_buy", signal_date=s["date"], l5p=float(s["l5p"]),
                   levels=[float(x) for x in s.get("levels", []) if x], hiscore=bool(s.get("hiscore")),
                   plan_qty=qty, plan_price=limit, last_price=prev, score=float(s.get("score", 0)),
                   dd52=float(s.get("dd52", 0)), mrsi=float(s.get("mrsi", 0)), depth=float(s.get("depth", 0)))
        if late:
            pos["status"] = "deferred"
            st["positions"][s["code"]] = pos
            n += 1
            continue
        res = place(api, cfg, st, "buy", pos, qty, limit, "신호 매수 (시가)")
        if res:
            pos.update(odno=res["odno"], org=res["org"])
            st["positions"][s["code"]] = pos
            cash -= qty * prev
            n += 1
    if shortfall > 0 and pk:
        sq = min(psell, math.ceil(shortfall * 1.02 / ppx))
        lim = rules_round(ppx * 0.99)
        ok = place(api, cfg, st, "sell", dict(code=pk["code"], name=pk["name"], last_price=ppx), sq, lim, "파킹 → 매수 자금")
        if not ok:
            for pos in st["positions"].values():
                if pos["status"] == "deferred":
                    pos["status"] = "closed"
                    pos["close_reason"] = "파킹 매도 실패로 못 삼"
            notify("매수 건너뜀", "파킹 ETF 매도 주문 실패 — 현금 부족분은 오늘 못 삼", cfg)
        else:
            log(f"파킹 {sq}주 시초가 매도 → 9:05 에 {sum(p['status'] == 'deferred' for p in st['positions'].values())}종목 매수")
    st["queue"] = []


def rules_round(x, up=False):
    from kis import round_tick
    return round_tick(x, up)


def job_open(cfg, st, api):
    holds, _ = api.balance()
    confirm_buys(cfg, st, api, holds, late=False)
    place_deferred(cfg, st, api)
    publish(cfg, st, api)


def place_deferred(cfg, st, api):
    """파킹 매도로 마련한 돈으로 9:05 에 매수 (시가 대비 갭 기준은 아침과 같음)"""
    todo = [p for p in st["positions"].values() if p["status"] == "deferred"]
    if not todo:
        return
    holds, acc = api.balance()
    cash = acc["d2_cash"]
    for pos in todo:
        p = api.price(pos["code"])
        if p.get("halt") or not p["price"] or p["price"] > pos["plan_price"]:
            pos["status"], pos["close_reason"] = "closed", "갭 5% 넘어 안 삼"
            continue
        qty = min(pos["plan_qty"], math.floor(cash * 0.98 / pos["plan_price"]))
        if qty <= 0 or qty * pos["plan_price"] < cfg["buy"]["min_order_krw"]:
            pos["status"], pos["close_reason"] = "closed", "파킹 매도 대금 부족"
            notify("매수 건너뜀", f"{pos['name']} 현금 부족 (파킹 매도가 덜 됐을 수 있음)", cfg)
            continue
        res = place(api, cfg, st, "buy", pos, qty, pos["plan_price"], "신호 매수 (파킹 매도 후)")
        if res:
            pos.update(status="pending_buy", late=True, plan_qty=qty, odno=res["odno"], org=res["org"])
            cash -= qty * p["price"]
        else:
            pos["status"], pos["close_reason"] = "closed", "주문 실패"


def confirm_buys(cfg, st, api, holds, late=False):
    for code, pos in list(st["positions"].items()):
        if pos["status"] != "pending_buy" or bool(pos.get("late")) != late:
            continue
        if cfg["dry_run"]:
            p = api.price(code)
            filled = p["open"] <= pos["plan_price"]
            qty, avg = (pos["plan_qty"], p["open"]) if filled else (0, 0)
        else:
            h = holds.get(code)
            qty, avg = (h["qty"], h["avg"]) if h else (0, 0)
            if qty < pos["plan_qty"] and pos.get("odno"):
                try:
                    api.cancel(pos["odno"], pos["org"])        # 남은 수량 취소 (갭 5% 넘어서 안 사진 경우 등)
                except Exception as e:
                    log("취소 실패(이미 체결/취소됐을 수 있음)", code, e)
        if qty > 0:
            pos["qty"] = qty
            pos["unit_cost"] = qty * avg
            rules.on_fill(pos, avg, cfg)
            pos["last_day"] = datetime.now().strftime("%Y-%m-%d")     # 매수한 날 = 0일째
            pos["invested"], pos["proceeds"], pos["entry_date"] = qty * avg, 0.0, datetime.now().strftime("%Y-%m-%d")
            st["last_action"] = f"{datetime.now():%m/%d} 매수 {pos['name']} {qty}주"
            notify("매수 체결", f"{pos['name']} {pos.get('score', 0):.0f}점 · {qty}주 @ {avg:,.0f} ({qty * avg:,.0f}원)\n"
                   f"손절 {pos['stop']:,.0f} ({pos['stop'] / avg - 1:+.1%}) · 저항선 {pos['arm']:,.0f} ({pos['arm'] / avg - 1:+.1%})", cfg)
        else:
            pos["status"] = "closed"
            pos["close_reason"] = "갭 5% 넘어 안 삼"
            log("매수 안 됨(갭)", pos["name"])


def job_close(cfg, st, api):
    holds, acc = api.balance()
    if any(p["status"] == "pending_buy" and p.get("late") for p in st["positions"].values()):
        confirm_buys(cfg, st, api, holds, late=True)       # 9:05 에 산 것 체결 확인
        holds, acc = api.balance()
    cash = acc["d2_cash"]
    for code, pos in st["positions"].items():
        if pos["status"] not in ("holding", "out"):
            continue
        try:
            bar, ind, p = bar_and_ind(api, code)
        except Exception as e:
            notify("시세 오류", f"{pos['name']} {e}", cfg)
            continue
        # ---- 안전장치: 분할·병합·유상증자 등으로 가격 기준이 바뀌었거나 거래정지면 판단 멈춤 ----
        warn = None
        if pos.get("frozen"):
            warn = f"정지 중 ({pos['frozen']}) — 확인 후 'python3 main.py adjust {code} 비율' 또는 'unfreeze {code}'"
        elif pos.get("last_close") and p["prev_close"] and abs(p["prev_close"] / pos["last_close"] - 1) > 0.15:
            pos["frozen"] = f"전일 종가가 기록과 {p['prev_close'] / pos['last_close'] - 1:+.0%} 다름 (분할·병합·권리락 의심)"
            warn = pos["frozen"]
        elif bar["locks"] and bar["locks"][-1] > pos.get("lock_seen", ""):
            pos["frozen"] = f"락 발생 {bar['locks'][-1]} (권리락·분할 등)"
            pos["lock_seen"] = bar["locks"][-1]
            warn = pos["frozen"]
        elif bar["volume"] == 0 and bar["high"] == 0:
            warn = "오늘 거래 없음 (거래정지 의심) — 오늘은 판단 건너뜀"
        if warn:
            notify("⚠ 확인 필요", f"{pos['name']}({code}): {warn}", cfg)
            pos["last_close"] = bar["close"] if bar["volume"] else pos.get("last_close")
            continue
        pos["days"] = pos.get("days", 0) + 1 if pos.get("last_day") != datetime.now().strftime("%Y-%m-%d") else pos.get("days", 0)
        pos["last_day"] = datetime.now().strftime("%Y-%m-%d")
        pos["today_low"], pos["last_price"], pos["last_close"] = bar["low"], bar["close"], bar["close"]
        d = dict(act="sell", reason=pos["force_sell"]) if pos.get("force_sell") else rules.decide(pos, bar, ind, cfg)
        if st.get("paused") and d["act"] in ("add", "reenter"):      # 멈춤 중엔 불타기·재매수도 안 함 (손절·익절은 그대로)
            log("멈춤 중 — 건너뜀", pos["name"], d["reason"])
            d = dict(act="none", reason="")
        pos["today"] = d
        c = bar["close"]
        if d["act"] == "sell":
            qty = holds.get(code, {}).get("sellable", pos.get("qty", 0)) if not cfg["dry_run"] else pos.get("qty", 0)
            sl = cfg["sell"].get("sell_limit", 0)
            if d["reason"] == "손절" and cfg["sell"].get("stop_market", True):
                sl = 0                                   # 손절은 시장가
            sell_px = max(rules_round(c * sl, up=True), int(p.get("lower") or 0)) if sl else None
            if place(api, cfg, st, "sell", pos, qty, sell_px, d["reason"]):
                pos["pending"] = dict(kind="sell", reason=d["reason"], qty=qty, price=c)
        elif d["act"] == "add":
            amt = min(d["mult"] * pos["unit_cost"], cfg["safety"]["max_order_krw"])
            if ind.get("val20"):
                amt = min(amt, cfg["buy"]["liquidity_cap"] * ind["val20"])
            limit = rules_round(min(c * 1.03, p["upper"] or 1e18))
            qty = math.floor(amt / c)          # 수량은 예상 체결가(종가) 기준, 지정가는 체결 보장용
            if amt > cash * 0.98 or qty <= 0:
                pos["add_skipped"] = True
                notify("불타기 건너뜀", f"{pos['name']} 현금 부족 (필요 {amt:,.0f})", cfg)
            elif place(api, cfg, st, "buy", pos, qty, limit, d["reason"]):
                pos["pending"] = dict(kind="add", qty=qty, price=c)
                cash -= qty * c
        elif d["act"] == "reenter":
            amt = min(pos["out_value"], cash * 0.98, cfg["safety"]["max_order_krw"])
            if ind.get("val20"):
                amt = min(amt, cfg["buy"]["liquidity_cap"] * ind["val20"])
            limit = rules_round(min(c * 1.03, p["upper"] or 1e18))
            qty = math.floor(amt / (c * 1.0005))
            if qty > 0 and place(api, cfg, st, "buy", pos, qty, limit, "재매수"):
                pos["pending"] = dict(kind="reenter", qty=qty, price=c)
                cash -= qty * c
        elif d["act"] == "close":
            pos["status"] = "closed"
            pos["close_reason"] = d["reason"]
    park_rebalance(cfg, st, api, holds, acc, cash)


def park_rebalance(cfg, st, api, holds, acc, cash):
    """마감 동시호가에 현금을 '계좌의 reserve 비율'로 맞춤: 남으면 파킹 ETF 매수, 모자라면 파킹 매도"""
    pk = park(cfg)
    if not pk:
        return
    pq, psell, ppx = park_held(cfg, holds)
    if not ppx:
        try:
            ppx = api.price(pk["code"])["price"]
        except Exception as e:
            log("파킹 시세 실패", e)
            return
    if not ppx:
        return
    target = acc["total"] * pk["reserve"]
    diff = cash - target                       # + 면 남는 현금, - 면 모자람
    if diff >= pk["min_trade_krw"]:
        q = math.floor(diff / (ppx * 1.003))
        if q > 0:
            place(api, cfg, st, "buy", dict(code=pk["code"], name=pk["name"], last_price=ppx), q,
                  rules_round(ppx * 1.003, up=True), "남는 현금 → 파킹")
    elif -diff >= pk["min_trade_krw"] and psell > 0:
        q = min(psell, math.ceil(-diff / (ppx * 0.997)))
        place(api, cfg, st, "sell", dict(code=pk["code"], name=pk["name"], last_price=ppx), q,
              rules_round(ppx * 0.99), "현금 보충 ← 파킹")


def job_after(cfg, st, api):
    holds, acc = api.balance()
    fills = {} if cfg["dry_run"] else {}
    if not cfg["dry_run"]:
        try:
            for f in api.today_fills():
                k = (f["code"], f["side"])
                q, a = fills.get(k, (0, 0))
                fills[k] = (q + f["qty"], a + f["qty"] * f["price"])
        except Exception as e:
            log("체결 조회 실패 — 잔고로만 확인", e)
    lines = []
    today_realized = [0.0]
    if any(p["status"] == "pending_buy" and p.get("late") for p in st["positions"].values()):
        confirm_buys(cfg, st, api, holds, late=True)
    for p in st["positions"].values():          # 못 산 채 남은 대기 매수 정리
        if p["status"] == "deferred":
            p["status"], p["close_reason"] = "closed", "9:05 매수 안 됨"
    for code, pos in st["positions"].items():
        if pos["status"] in ("holding", "out") and not cfg["dry_run"]:
            try:
                pos["last_close"] = api.price(code)["price"] or pos.get("last_close")   # 15:30 확정 종가
            except Exception:
                pass
        pd_ = pos.pop("pending", None)
        if not pd_:
            continue
        h = holds.get(code)
        if pd_["kind"] == "sell":
            sold = pd_["qty"] if cfg["dry_run"] else pos.get("qty", 0) - (h["qty"] if h else 0)
            if sold > 0:
                q, a = fills.get((code, "sell"), (sold, sold * pd_["price"]))
                value = a
                pos["qty"] = pos.get("qty", 0) - sold
                pos["proceeds"] = pos.get("proceeds", 0) + value
                pos.pop("force_sell", None)
                rules.after_sell(pos, pd_["reason"], value, cfg)
                inv = pos.get("invested") or pos.get("unit_cost") or 1
                won = pos["proceeds"] - inv
                held = (datetime.now() - datetime.strptime(pos.get("entry_date", datetime.now().strftime("%Y-%m-%d")), "%Y-%m-%d")).days
                if pos["status"] == "closed":
                    st["realized"] = st.get("realized", 0) + won
                    today_realized[0] += won
                    lines.append(f"🔴 매도 {pos['name']} ({pd_['reason']}) {won:+,.0f}원 ({won / inv:+.1%}) · {held}일 보유")
                else:
                    lines.append(f"🟡 손절 {pos['name']} {won:+,.0f}원 ({won / inv:+.1%}) — 10일간 재매수 대기")
            else:
                pos["force_sell"] = pd_["reason"]      # 안 팔렸으면 내일 다시 매도
                lines.append(f"⚠ 매도 안 됨 {pos['name']} — 내일 다시")
        elif pd_["kind"] in ("add", "reenter"):
            got = pd_["qty"] if cfg["dry_run"] else (h["qty"] if h else 0) - pos.get("qty", 0)
            if got > 0:
                q, a = fills.get((code, "buy"), (got, got * pd_["price"]))
                px = a / q if q else pd_["price"]
                pos["qty"] = pos.get("qty", 0) + got
                pos["invested"] = pos.get("invested", 0) + got * px
                if pd_["kind"] == "add":
                    rules.after_add(pos, px, cfg)
                    lines.append(f"🟢 불타기 {pos['name']} {got}주 @ {px:,.0f} ({got * px:,.0f}원) · 새 손절 {pos['stop']:,.0f}")
                else:
                    rules.after_reenter(pos, px, cfg)
                    lines.append(f"🟢 재매수 {pos['name']} {got}주 @ {px:,.0f} · 새 손절 {pos['stop']:,.0f}")
            elif pd_["kind"] == "add":
                pos["add_skipped"] = True
    # 증권사 잔고와 내 기록이 다르면 알림 (직접 사고팔았거나 오류)
    mine = {c: p.get("qty", 0) for c, p in st["positions"].items() if p["status"] == "holding"}
    if not cfg["dry_run"]:
        pk = park(cfg)
        m2 = main2_live_codes()
        for c in set(mine) | set(holds):
            if (pk and c == pk["code"]) or c in m2:
                continue
            if mine.get(c, 0) != holds.get(c, {}).get("qty", 0):
                lines.append(f"⚠ 수량 불일치 {c}: 기록 {mine.get(c, 0)} / 계좌 {holds.get(c, {}).get('qty', 0)}")
    # 끝난 포지션은 기록으로 옮김
    for c in [c for c, p in st["positions"].items() if p["status"] == "closed"]:
        st["history"].append(st["positions"].pop(c))
    hold = [p for p in st["positions"].values() if p["status"] == "holding"]
    today = datetime.now().strftime("%Y-%m-%d")
    st.setdefault("ledger", [])
    rows, unreal = [], 0.0
    for p in sorted(hold, key=lambda p: p.get("entry_date", "")):
        px = p.get("last_close") or p.get("last_price") or p.get("entry", 0)
        net = (p.get("invested") or 0) - (p.get("proceeds") or 0)
        val = p.get("qty", 0) * px
        unreal += val - net
        tag = " 🔥불타기" if p.get("added") else (" ↺재매수" if p.get("used_reentry") else "")
        rows.append(f"· {p['name']} {px:,.0f} ({val - net:+,.0f}원, {val / net - 1 if net else 0:+.1%}) {p.get('days', 0)}일째 · 손절 {p.get('stop', 0):,.0f}{tag}")
    realized = st.get("realized", 0)
    # 입금은 손익이 아니라서, 수익은 '실현손익 + 보유 평가손익'으로만 계산 (매달 넣는 돈에 안 흔들림)
    if not st["ledger"] or st["ledger"][-1]["date"] != today:
        st["ledger"].append({"date": today, "equity": acc["total"], "realized": today_realized[0], "pnl": realized + unreal})
    st["ledger"] = st["ledger"][-800:]
    prev_pnl = st["ledger"][-2]["pnl"] if len(st["ledger"]) > 1 and "pnl" in st["ledger"][-2] else 0.0
    head = (f"총평가 {acc['total']:,.0f}원 · 보유 {len(hold)}종목"
            f"{' · 재매수 대기 ' + str(sum(p['status'] == 'out' for p in st['positions'].values())) if any(p['status'] == 'out' for p in st['positions'].values()) else ''}\n"
            f"투자손익 누적 {realized + unreal:+,.0f} (오늘 {realized + unreal - prev_pnl:+,.0f})\n"
            f"└ 실현 {realized:+,.0f} (오늘 {today_realized[0]:+,.0f}) · 보유 평가 {unreal:+,.0f}")
    pv = park_value(cfg, holds)
    if pv:
        gw, gp = park_gain(cfg, holds)
        head += f"\n💤 파킹 ETF {pv:,.0f}원 ({gw:+,.0f}원, {gp:+.2f}%) · 현금 {acc['d2_cash']:,.0f}원"
    head += "\n" + review(cfg, st, acc, realized + unreal, today)
    body = "\n".join([head] + lines + (["[보유]"] + rows if rows else []))
    notify("오늘 마감", body, cfg)
    with open(store.DATA / "journal.md", "a", encoding="utf-8") as f:        # 일지 파일
        f.write(f"\n## {today}\n" + body + "\n")
    st["orders"] = [o for o in st["orders"] if o["date"] >= (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")]
    if lines:
        st["last_action"] = f"{datetime.now():%m/%d} " + lines[0].lstrip("🔴🟡🟢⚠ ")[:40]
    backup(st)
    publish(cfg, st, api, holds, acc)
    ping = os.getenv("HEALTHCHECK_URL", "")
    if ping:                                   # 외부 감시: 하루라도 안 오면 그쪽에서 경고 메일
        try:
            requests.get(ping, timeout=10)
        except Exception:
            pass


REVIEW_DEFAULT = dict(min_trades=50, min_winrate=0.30, min_ratio=2.0, max_drawdown=0.25)


def review(cfg, st, acc, pnl, today):
    """점검 기준: 성과가 백테스트와 크게 어긋나면 신규 매수·불타기·재매수만 멈춤 (보유 종목 손절·익절은 계속)
    - 거래 50건 이상인데 승률 30% 미만 또는 손익비(평균 수익 ÷ 평균 손실) 2 미만
    - 투자손익이 고점 대비 계좌의 25% 넘게 줄어듦 (입금은 손익이 아니라서 안 섞임)"""
    R = dict(REVIEW_DEFAULT, **(cfg.get("review") or {}))
    res = [(p.get("proceeds") or 0) - p["invested"] for p in st.get("history", []) if p.get("invested")]
    n = len(res)
    wins, loss = [x for x in res if x > 0], [-x for x in res if x <= 0]
    wr = len(wins) / n if n else 0.0
    ratio = (sum(wins) / len(wins)) / (sum(loss) / len(loss)) if wins and loss and sum(loss) > 0 else None
    pk = st.get("perf_peak")
    if not pk or pnl >= pk["pnl"]:
        st["perf_peak"] = pk = {"pnl": pnl, "equity": acc["total"], "date": today}
    dd = (pnl - pk["pnl"]) / pk["equity"] if pk["equity"] else 0.0
    line = f"📊 누적 {n}건" + (f" · 승률 {wr:.0%}" if n else "") + (f" · 손익비 {ratio:.1f}" if ratio is not None else "") + f" · 고점 대비 {dd:+.1%}"
    if n and n < R["min_trades"]:
        line += f" (점검은 {R['min_trades']}건부터)"
    why = []
    if n >= R["min_trades"]:
        if wr < R["min_winrate"]:
            why.append(f"승률 {wr:.0%} (기준 {R['min_winrate']:.0%})")
        if ratio is not None and ratio < R["min_ratio"]:
            why.append(f"손익비 {ratio:.1f} (기준 {R['min_ratio']:.1f})")
    if dd <= -R["max_drawdown"]:
        why.append(f"고점 대비 {dd:.0%} (기준 -{R['max_drawdown']:.0%})")
    if why and not st.get("paused"):
        st["paused"] = {"date": today, "why": ", ".join(why)}
        notify("⏸ 점검 필요 — 신규 매수 멈춤", f"{st['paused']['why']}\n보유 종목 손절·익절은 계속 돌아가요."
               f"\n점검 후 다시 시작: python3 main.py resume", cfg)
    if st.get("paused"):
        line += f"\n⏸ 신규 매수 멈춤 ({st['paused']['date']} · {st['paused']['why']})"
    now = datetime.now()
    if now.month == 1 and st.get("yearly_review") != str(now.year):      # 1년에 한 번
        st["yearly_review"] = str(now.year)
        notify("📅 연 1회 점검 시기", "작년 데이터까지 넣어 백테스트를 다시 돌려 보고, 성과가 약해지는 추세인지 확인하세요.", cfg)
    return line


def job_resume(cfg, st, api=None):
    if not st.get("paused"):
        print("멈춘 상태 아님")
        return
    was = st.pop("paused")
    st["perf_peak"] = None                    # 고점 기준을 지금부터 다시 잡음 (바로 다시 걸리지 않게)
    notify("▶ 신규 매수 다시 시작", f"{was['date']} 멈춤 해제 ({was['why']})", cfg)
    print("해제됨")


def publish(cfg, st, api, holds=None, acc=None):
    """폰 위젯용 상태를 ntfy '<주제>-status' 에 조용히 올림 (알림 안 울림, 12시간 보관)"""
    import json
    topic = os.getenv("NTFY_TOPIC", "")
    if not topic:
        return
    try:
        if holds is None or acc is None:
            holds, acc = api.balance()
        rows, unreal = [], 0.0
        for c, p in st["positions"].items():
            if p["status"] != "holding":
                continue
            px = (holds.get(c) or {}).get("price") or p.get("last_close") or p.get("entry", 0)
            net = (p.get("invested") or 0) - (p.get("proceeds") or 0)
            val = p.get("qty", 0) * px
            unreal += val - net
            rows.append({"n": p["name"], "p": round((val / net - 1) * 100, 1) if net else 0.0,
                         "w": round(val - net), "a": bool(p.get("added")), "d": p.get("entry_date", "")})
        rows.sort(key=lambda r: r["d"])
        for c, p in main2_live_codes().items():        # 메인2 보유 종목도 표시 (② 표시)
            h = holds.get(c) or {}
            if h.get("qty"):
                rows.append({"n": "②" + p["name"], "p": round((h["price"] / p["entry"] - 1) * 100, 1),
                             "w": round((h["price"] - p["entry"]) * h["qty"]), "a": False, "d": p.get("entry_time", "")[:10]})
        pv = park_value(cfg, holds)
        if pv:                                  # 파킹 ETF 도 한 줄로 (맨 위, 종목 수에는 안 셈)
            gw, gp = park_gain(cfg, holds)
            rows.insert(0, {"n": f"💤파킹 {pv / 1e4:,.0f}만 ({gw:+,.0f}원)", "p": round(gp, 2), "w": round(gw), "a": False, "d": ""})
        pnl = st.get("realized", 0) + unreal
        led = [x for x in st.get("ledger", []) if x["date"] < datetime.now().strftime("%Y-%m-%d") and "pnl" in x]
        mode = "정지" if stopped(cfg) else ("기록모드" if cfg["dry_run"] else ("실전·매수멈춤" if st.get("paused") else "실전"))
        # 파킹 ETF 는 '현금'으로 보여줌
        data = {"t": datetime.now().strftime("%m/%d %H:%M"), "mode": mode, "total": round(acc["total"]),
                "cash": round(acc.get("d2_cash", 0) + pv), "stock": round(acc.get("stock", 0) - pv), "pnl": round(pnl), "today": round(pnl - (led[-1]["pnl"] if led else 0)),
                "n": len(rows) - (1 if pv else 0), "hold": rows, "last": st.get("last_action", "")}
        requests.post("https://ntfy.sh/", json={"topic": topic + "-status", "message": json.dumps(data, ensure_ascii=False),
                                               "priority": 1}, timeout=10)
    except Exception as e:
        log("위젯 상태 올리기 실패", repr(e))


def job_publish(cfg, st, api):
    publish(cfg, st, api)


def backup(st):
    """하루 한 번 상태 파일 백업 (data/backup, 60일 보관)"""
    import json
    b = store.DATA / "backup"
    b.mkdir(exist_ok=True)
    (b / f"state_{datetime.now():%Y%m%d}.json").write_text(json.dumps(st, ensure_ascii=False, default=str), encoding="utf-8")
    for f in sorted(b.glob("state_*.json"))[:-60]:
        f.unlink()


def job_adjust(cfg, st, api, code=None, ratio=None):
    """분할·병합 등으로 가격 기준이 바뀌었을 때 손절선·고점·저항선을 비율만큼 조정하고 정지 해제
    예) 1주 → 5주 액면분할이면 가격이 1/5 → ratio 0.2"""
    pos = st["positions"].get(code)
    if not pos or ratio is None:
        print("사용법: python3 main.py adjust 종목코드 비율   (예: adjust 005930 0.2)")
        return
    for k in ("entry0", "entry", "stop", "peak", "arm", "l5p", "lo_out", "last_close", "last_price"):
        if pos.get(k):
            pos[k] = pos[k] * ratio
    if api is not None:
        holds, _ = api.balance()
        if code in holds:
            pos["qty"] = holds[code]["qty"]
    pos.pop("frozen", None)
    print(f"{pos['name']} 기준가격 ×{ratio} 조정, 수량 {pos.get('qty')} · 정지 해제")


def job_unfreeze(cfg, st, api, code=None):
    pos = st["positions"].get(code)
    if pos:
        pos.pop("frozen", None)
        pos["last_close"] = None
        print(f"{pos['name']} 정지 해제 (가격 조정 없이)")


def job_check(cfg, st, api):
    """연결 점검: 토큰 · 잔고 · 시세 · 휴장일 (주문은 안 냄)"""
    api.token()
    print("토큰 OK")
    holds, acc = api.balance()
    print(f"잔고 OK — 총평가 {acc['total']:,.0f} · 주문가능(D+2) {acc['d2_cash']:,.0f} · 보유 {len(holds)}종목")
    p = api.price("005930")
    print(f"시세 OK — 삼성전자 {p['price']:,.0f} (전일 {p['prev_close']:,.0f})")
    d = api.daily("005930", 130)
    print(f"일봉 OK — {len(d)}개 ({d[0]['date']}~{d[-1]['date']})")
    print("오늘 장 여는 날:", api.is_open_day())
    try:
        data = requests.get(cfg["signals_url"], timeout=20).json() if cfg["signals_url"].startswith("http") else {}
        print(f"신호 파일 OK — {data.get('updated')} · 신호 {len(data.get('signals', []))}건")
    except Exception as e:
        print("신호 파일 못 받음:", e)


def job_status(cfg, st, api):
    print(f"모드 {cfg['mode']} · dry_run {cfg['dry_run']} · 정지 {stopped(cfg)}")
    for p in st["positions"].values():
        print(f" {p['status']:11s} {p['name']}({p['code']}) 수량 {p.get('qty', '-')} 매수가 {p.get('entry', p.get('plan_price', 0)):,.0f} "
              f"손절 {p.get('stop', 0):,.0f} 고점 {p.get('peak', 0):,.0f} 저항 {p.get('arm', 0):,.0f} 저항도달 {p.get('armed')} "
              f"불타기 {p.get('added')} 재매수 {p.get('used_reentry')} {p.get('days', 0)}일째")
    print("내일 살 목록:", [s["name"] for s in st["queue"]])


WINDOWS = {"morning": ("08:30", "08:59"), "open": ("09:01", "09:30"), "close": ("15:20", "15:28"),
           "after": ("15:31", "17:59"), "evening": ("16:00", "23:59")}
JOBS = {"evening": job_evening, "morning": job_morning, "open": job_open, "close": job_close,
        "after": job_after, "status": job_status, "check": job_check, "adjust": job_adjust, "unfreeze": job_unfreeze,
        "publish": job_publish, "resume": job_resume}


def main2_live_codes():
    """메인2(1시간봉 돌파)가 실제로 들고 있는 종목 — 잔고 대조·위젯에 씀 (메인2 파일이 없으면 빈 값)"""
    try:
        import json
        m = json.loads((store.DATA / "main2.json").read_text(encoding="utf-8"))
        return {c: p for c, p in m.get("positions", {}).items() if not p.get("dry")}
    except Exception:
        return {}


def main(argv):
    if len(argv) > 1 and argv[1] == "main2":          # 메인2 (1시간봉 돌파) — 별도 모듈
        load_env()
        import main2
        return main2.cli(argv[2:], load_cfg())
    if len(argv) < 2 or argv[1] not in JOBS:
        print(__doc__)
        return 1
    name, force = argv[1], "--force" in argv
    load_env()
    cfg = load_cfg()
    st = store.load()
    if name == "status":
        job_status(cfg, st, None)
        return 0
    if name == "resume":
        job_resume(cfg, st)
        store.save(st)
        return 0
    if name in ("adjust", "unfreeze"):
        code = argv[2] if len(argv) > 2 else None
        if name == "adjust":
            ratio = float(argv[3]) if len(argv) > 3 else None
            try:
                api = broker(cfg)
            except Exception:
                api = None
            job_adjust(cfg, st, api, code, ratio)
        else:
            job_unfreeze(cfg, st, None, code)
        store.save(st)
        return 0
    if stopped(cfg) and name in ("morning", "close"):
        notify("정지 상태", f"{name} 작업 건너뜀 (config enabled=false 또는 STOP 파일)", cfg)
        return 0
    now = datetime.now().strftime("%H:%M")
    if not force and name in WINDOWS and not (WINDOWS[name][0] <= now <= WINDOWS[name][1]):
        log(f"{name}: 실행 시간 아님 ({now}) — --force 로 강제 실행 가능")
        return 0
    try:
        api = broker(cfg)
        if not force and name not in ("evening", "check", "publish") and not api.is_open_day():
            log("휴장일")
            return 0
        log(f"=== {name} 시작 ({cfg['mode']}{' · dry_run' if cfg['dry_run'] else ''})")
        JOBS[name](cfg, st, api)
    except Exception as e:
        import traceback
        log(traceback.format_exc())
        notify("자동매매 오류", f"{name}: {e!r}", cfg)
        return 1
    finally:
        store.save(st)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
