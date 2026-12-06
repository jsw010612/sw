"""앱 '자동매매' 화면용 상세 상태 — ntfy '<주제>-book' 에 올림 (알림 안 울림)

위젯용 요약(-status)과 달리 보유 종목마다 점수·손절선·매수 이유 등 자세한 내용을 담는다.
ntfy 는 글 하나가 4096바이트를 넘으면 안 돼서, 전체 JSON 을 여러 조각으로 나눠 올리고 앱이 다시 이어 붙인다.
  조각 형식:  <묶음번호>|<몇 번째>|<전체 조각 수>|<내용>
읽기만 하는 기능이라 매매에는 영향이 없고, 실패해도 기록만 남기고 넘어간다.
"""
import json
import os
import time
from datetime import datetime

import requests

import store

TS = store.DATA / "book_ts.json"
CHUNK = 3000            # 조각 하나의 최대 바이트 (ntfy 한도 4096)


def _due(force):
    """너무 자주 올리지 않게: 장중(평일 9~16시) 55분, 그 외 170분 간격. force 면 바로."""
    if force:
        return True
    try:
        last = json.loads(TS.read_text())["t"]
    except Exception:
        return True
    now = datetime.now()
    market = now.weekday() < 5 and 9 <= now.hour < 16
    return time.time() - last >= (55 if market else 170) * 60


def _main_rows(st, holds):
    rows, out = [], []
    for c, p in st["positions"].items():
        if p["status"] == "holding":
            h = holds.get(c) or {}
            px = h.get("price") or p.get("last_close") or p.get("entry", 0)
            net = (p.get("invested") or 0) - (p.get("proceeds") or 0)
            val = p.get("qty", 0) * px
            flags = []
            if p.get("added"):
                flags.append("불타기함")
            if p.get("be"):
                flags.append("본전 보호")
            if p.get("armed"):
                flags.append("트레일링 중")
            if p.get("used_reentry"):
                flags.append("재매수분")
            if p.get("frozen"):
                flags.append("⚠ 확인 필요")
            if p.get("force_sell"):
                flags.append("내일 매도")
            rows.append(dict(s="바닥", c=c, n=p["name"], q=p.get("qty", 0), a=round(net / p["qty"]) if p.get("qty") else 0, p=round(px),
                             r=round((val / net - 1) * 100, 1) if net else 0.0, w=round(val - net), v=round(val), d=p.get("entry_date", ""),
                             days=p.get("days", 0), stop=round(p.get("stop") or 0), peak=round(p.get("peak") or 0),
                             arm=round(p.get("arm") or 0), sc=round(p.get("score") or 0), dd=round(p.get("dd52") or 0),
                             mr=round(p.get("mrsi") or 0), dep=round(p.get("depth") or 0, 2), f=flags))
        elif p["status"] == "out":
            out.append(dict(n=p["name"], c=c, days=p.get("out_days", 0), loss=round((p.get("proceeds") or 0) - (p.get("invested") or 0))))
    rows.sort(key=lambda r: r["d"])
    return rows, out


def _main2(holds):
    try:
        m = json.loads((store.DATA / "main2.json").read_text(encoding="utf-8"))
    except Exception:
        return [], [], [], None
    import main2_core as C
    rows = []
    for c, p in m.get("positions", {}).items():
        h = holds.get(c) or {}
        px = h.get("price") or p["entry"]
        tg = C.target_of(p.get("d60"), p["entry"])
        flags = []
        if p.get("dry"):
            flags.append("기록모드")
        if p.get("selling"):
            flags.append("매도 주문 중")
        if p.get("sell_at_open"):
            flags.append("내일 시가 매도")
        rows.append(dict(s="메인2", c=c, n=p["name"], q=p["qty"], a=round(p["entry"]), p=round(px), r=round((px / p["entry"] - 1) * 100, 1),
                         w=round((px - p["entry"]) * p["qty"]), v=round(px * p["qty"]), d=p.get("entry_time", ""), bars=p.get("bars", 0),
                         stop=round(p["stop"]), tgt=round(tg) if tg else 0, f=flags))
    hist = [dict(s="메인2", n=h["name"], r=round(h["pnl"] * 100, 1), w=round(h["won"]), why=h.get("reason", ""), d=str(h.get("exit_time", ""))[:10],
                 dry=bool(h.get("dry"))) for h in m.get("history", [])[-12:]]
    q = [dict(n=x["name"], why="내일 시가 매수") for x in m.get("queue", [])]
    hs = [h for h in m.get("history", []) if not h.get("dry")]
    stat = dict(n=len(hs), win=round(sum(h["pnl"] > 0 for h in hs) / len(hs) * 100) if hs else 0, pnl=round(sum(h["won"] for h in hs)))
    return rows, hist, q, stat


def build(cfg, st, holds, acc, pv=0.0, pnl=0.0, today=0.0, mode=""):
    rows, out = _main_rows(st, holds)
    rows2, hist2, q2, stat2 = _main2(holds)
    hist = []
    for p in st.get("history", [])[-12:]:
        if not p.get("invested"):
            continue
        won = (p.get("proceeds") or 0) - p["invested"]
        hist.append(dict(s="바닥", n=p["name"], r=round(won / p["invested"] * 100, 1), w=round(won), why=p.get("close_reason", ""),
                         d=p.get("exit_date") or p.get("last_day", "")))
    hist = sorted(hist + hist2, key=lambda x: x["d"], reverse=True)[:15]
    done = [(p.get("proceeds") or 0) - p["invested"] for p in st.get("history", []) if p.get("invested")]
    wins, loss = [x for x in done if x > 0], [-x for x in done if x <= 0]
    stat = dict(n=len(done), win=round(len(wins) / len(done) * 100) if done else 0,
                ratio=round((sum(wins) / len(wins)) / (sum(loss) / len(loss)), 1) if wins and loss and sum(loss) > 0 else 0)
    stock_main = sum(r["v"] for r in rows)
    stock_m2 = sum(r["v"] for r in rows2 if "기록모드" not in r["f"])
    m2c = cfg.get("main2") or {}
    return dict(v=1, t=datetime.now().strftime("%Y-%m-%d %H:%M"), mode=mode, total=round(acc["total"]), cash=round(acc.get("d2_cash", 0)),
                park=round(pv), main=round(stock_main), m2=round(stock_m2), pnl=round(pnl), today=round(today),
                paused=(st.get("paused") or {}).get("why", ""), hold=rows + rows2, out=out,
                queue=[dict(n=q["name"], sc=round(float(q.get("score", 0)))) for q in st.get("queue", [])] + q2,
                hist=hist, stat=stat, stat2=stat2,
                cfg=dict(m2=bool(m2c.get("enabled")), m2dry=bool(m2c.get("dry_run", True)), budget=m2c.get("budget", 0.25),
                         park=bool((cfg.get("parking") or {}).get("enabled")), maxpos=cfg["buy"]["max_positions"], m2pos=m2c.get("max_pos", 5)),
                last=st.get("last_action", "")[:80])


def chunks(text, size=CHUNK):
    out, cur, n = [], [], 0
    for ch in text:
        b = len(ch.encode("utf-8"))
        if n + b > size:
            out.append("".join(cur))
            cur, n = [], 0
        cur.append(ch)
        n += b
    if cur:
        out.append("".join(cur))
    return out


def publish(cfg, st, holds, acc, pv=0.0, pnl=0.0, today=0.0, mode="", force=False):
    topic = os.getenv("NTFY_TOPIC", "")
    if not topic or not _due(force):
        return False
    try:
        text = json.dumps(build(cfg, st, holds, acc, pv, pnl, today, mode), ensure_ascii=False, separators=(",", ":"))
        parts = chunks(text)
        bid = datetime.now().strftime("%m%d%H%M%S")
        for i, part in enumerate(parts):
            requests.post("https://ntfy.sh/", json={"topic": topic + "-book", "message": f"{bid}|{i}|{len(parts)}|{part}", "priority": 1}, timeout=10)
        TS.write_text(json.dumps({"t": time.time()}))
        return True
    except Exception as e:
        store.log("앱 상세 상태 올리기 실패", repr(e))
        return False
