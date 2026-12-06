"""상태 저장 (data/state.json) · 매매 기록 (data/trades.csv) · 실행 기록 (data/log.txt) · 폰 알림"""
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)
STATE = DATA / "state.json"


def load():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"positions": {}, "queue": [], "orders": [], "history": []}


def save(st):
    tmp = STATE.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(STATE)          # 쓰다가 꺼져도 파일 안 깨지게


def log(*a):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(DATA / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def trade_log(**row):
    f = DATA / "trades.csv"
    new = not f.exists()
    keys = ["time", "mode", "code", "name", "side", "qty", "price", "amount", "reason", "odno", "dry_run"]
    with open(f, "a", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **row})


def notify(title, msg, cfg):
    log(f"[알림] {title} | {msg}")
    topic = os.getenv("NTFY_TOPIC", "")
    if not (cfg.get("notify", {}).get("ntfy") and topic):
        return
    try:
        # ntfy 는 4096바이트가 넘는 글을 첨부파일로 바꿔 버림 → 길면 잘라서 보냄 (전체 내용은 log.txt·journal.md 에 있음)
        raw = msg.encode("utf-8")
        if len(raw) > 3600:
            msg = raw[:3600].decode("utf-8", "ignore") + "\n…(길어서 줄임)"
        # JSON 방식으로 보내야 한글 제목이 안 깨짐
        requests.post("https://ntfy.sh/", json={"topic": topic, "title": title[:200], "message": msg}, timeout=10)
    except Exception as e:
        log("알림 실패", repr(e))
