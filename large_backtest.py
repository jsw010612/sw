"""
대형주저장 — 대형주 전략 실험용 데이터 저장 (분석은 따로)

시총 상위 N개(기본 200) 종목의
  · 일봉 (시가·고가·저가·종가·거래량)  : 네이버 차트
  · 외국인·기관 하루 순매매량 (주)     : 네이버 '외국인·기관 순매매' 페이지 (20일씩)
을 기간(년)만큼 받아 state/large_daily.csv.gz, state/large_meta.csv 에 저장

실행: Actions → 백테스트 → 전략 '대형주저장', 기간 8, 시총 상위 200
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

import scan
from flow_backtest import _frgn_page, INFO
from ma_backtest import log

YEARS = int(os.getenv("BT_YEARS", "8") or 8)
TOP = min(int(os.getenv("BT_TOP", "200") or 200), 400)
BUDGET = 150 * 60          # 최대 150분 (Actions 제한 180분)


def main():
    t0 = time.time()
    uni = [s for s in scan.fetch_universe() if not s["name"].endswith(("우", "우B", "우C"))][:TOP]
    days = int(YEARS * 250) + 60
    pages = days // 20 + 2
    log(f"대형주 {len(uni)}개 · {YEARS}년 · 수급 {pages}페이지씩")

    # 1) 일봉
    px = {}

    def daily(s):
        try:
            d = scan.naver_daily(s["code"], count=days + 300, market=s["market"])
            return s["code"], d
        except Exception as e:
            log("일봉 오류", s["code"], type(e).__name__)
            return s["code"], None

    with ThreadPoolExecutor(6) as ex:
        for code, d in ex.map(daily, uni):
            if d is not None and len(d) > 250:
                px[code] = d
    log(f"일봉 {len(px)}/{len(uni)}개 · {time.time() - t0:.0f}초")

    # 2) 외국인·기관 순매매
    flow = {c: {} for c in px}
    fails = [0]

    def get(job):
        code, p = job
        if time.time() - t0 > BUDGET:
            return code, None
        for k in range(3):
            try:
                rows = _frgn_page(code, p)
                if rows:
                    return code, rows
            except Exception:
                pass
            time.sleep(0.5 * (k + 1))
        fails[0] += 1
        return code, None

    jobs = [(c, p) for c in px for p in range(1, pages + 1)]
    done = 0
    with ThreadPoolExecutor(8) as ex:
        for code, rows in ex.map(get, jobs):
            done += 1
            if rows:
                flow[code].update(rows)
            if done % 2000 == 0:
                log(f"  수급 {done}/{len(jobs)} · 실패 {fails[0]} · {time.time() - t0:.0f}초")

    # 3) 합쳐서 저장
    out = []
    start = pd.Timestamp(datetime.now()) - pd.Timedelta(days=int(YEARS * 365) + 400)
    for code, d in px.items():
        d = d[d.index >= start].copy()
        f = pd.DataFrame(flow[code], index=["fclose", "ins", "frg"]).T if flow[code] else pd.DataFrame(columns=["fclose", "ins", "frg"])
        d = d.join(f[["ins", "frg"]], how="left")
        d["code"] = code
        out.append(d.reset_index())
    df = pd.concat(out, ignore_index=True)
    df = df[["code", "date", "open", "high", "low", "close", "volume", "frg", "ins"]]
    df.to_csv(scan.STATE / "large_daily.csv.gz", index=False, compression="gzip")
    pd.DataFrame(uni).to_csv(scan.STATE / "large_meta.csv", index=False)

    cover = df.groupby("code").apply(lambda g: g.frg.notna().mean(), include_groups=False)
    info = [f"종목 {len(px)}개 · 행 {len(df):,}", f"기간 {df.date.min().date()} ~ {df.date.max().date()}",
            f"수급 채워진 비율 중앙 {cover.median():.0%} · 요청 실패 {fails[0]}", f"참고: {INFO}"]
    (scan.STATE / "backtest.md").write_text(
        "# 대형주 데이터 저장\n\n- 실행: " + datetime.now().strftime("%Y-%m-%d %H:%M") + "\n- " + "\n- ".join(info) +
        "\n- 파일: state/large_daily.csv.gz, state/large_meta.csv\n\n_계산 시간 " + f"{time.time() - t0:.0f}초_",
        encoding="utf-8")
    log("\n".join(info))


if __name__ == "__main__":
    main()
