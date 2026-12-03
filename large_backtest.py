"""
대형주저장 — 대형주 전략 실험용 데이터 저장 (분석은 따로)

시총 상위 N개(기본 200) 종목의
  · 일봉 (시가·고가·저가·종가·거래량)  : 네이버 차트
  · 외국인·기관 하루 순매매량 (주)     : pykrx → 네이버 모바일 → 네이버 PC 중 되는 것
종목은 해마다 1월 초 시총 상위 N개를 합친 것 (생존 편향 줄임) · 상위였던 연도는 large_meta.csv 의 years
을 기간(년)만큼 받아 state/large_daily.csv.gz, state/large_meta.csv 에 저장

실행: Actions → 백테스트 → 전략 '대형주저장', 기간 8, 시총 상위 200
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import scan
from flow_backtest import _frgn_page, _num, INFO
from ma_backtest import log

YEARS = int(os.getenv("BT_YEARS", "8") or 8)
TOP = min(int(os.getenv("BT_TOP", "200") or 200), 400)
BUDGET = 150 * 60          # 최대 150분 (Actions 제한 180분)
MOBILE_SIZE = [100]


def universe_by_year():
    """해마다 1월 첫 거래일 기준 시총 상위 TOP 을 뽑아 합침 (그때 컸다가 지금 작아진 종목도 포함 → 생존 편향 줄임)
    member: {종목코드: [그 종목이 상위였던 연도들]} — 분석할 때 그해 상위였던 종목만 매매"""
    member, names = {}, {}
    try:
        from pykrx import stock
        now = datetime.now()
        years = list(range(now.year - YEARS, now.year + 1))
        for y in years:
            if y != years[0] and not member:
                break                      # 첫 해부터 실패면 거래소가 막힌 것 — 나머지 해는 건너뜀
            d = None
            for day in range(2, 15):
                dt = f"{y}01{day:02d}"
                if pd.Timestamp(dt) > pd.Timestamp(now):
                    break
                try:
                    c = pd.concat([stock.get_market_cap_by_ticker(dt, market=m) for m in ("KOSPI", "KOSDAQ")])
                    if len(c) > 500 and c["시가총액"].sum() > 0:
                        d = c
                        break
                except Exception:
                    pass
            if d is None:
                log(f"  {y} 시총 목록 실패")
                continue
            d = d.sort_values("시가총액", ascending=False)
            picked = 0
            for code in d.index:
                code = str(code).zfill(6)
                if code not in names:
                    try:
                        names[code] = stock.get_market_ticker_name(code) or code
                    except Exception:
                        names[code] = code
                nm = str(names[code])
                if nm.endswith(("우", "우B", "우C")) or any(w in nm for w in scan.ETF_WORDS) or "스팩" in nm:
                    continue
                member.setdefault(code, []).append(y)
                picked += 1
                if picked >= TOP:
                    break
            log(f"  {y}년 초 시총 상위 {picked}개")
    except Exception as e:
        log(f"연도별 시총 실패 {type(e).__name__}: {str(e)[:120]} — 지금 시총 순위로 대신")
    if len(member) < TOP:
        cur = [s for s in scan.fetch_universe() if not s["name"].endswith(("우", "우B", "우C"))][:TOP]
        y = datetime.now().year
        return cur, {s["code"]: list(range(y - YEARS, y + 1)) for s in cur}
    known = {s["code"]: s for s in scan.fetch_universe()}
    uni = [dict(code=c, name=names.get(c, c), market=known.get(c, {}).get("market", "KS"),
                cap=known.get(c, {}).get("cap", 0)) for c in member]
    log(f"연도별 상위 합집합 {len(uni)}개 (지금 상장 {sum(c in known for c in member)}개)")
    return uni, member


def main():
    t0 = time.time()
    uni, member = universe_by_year()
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

    # 2) 외국인·기관 순매매 — 되는 경로를 먼저 시험해서 고름 (pykrx → 네이버 모바일 → 네이버 PC)
    flow = {c: {} for c in px}
    fails = [0]
    end = datetime.now()
    fromd = (end - pd.Timedelta(days=int(YEARS * 365) + 30)).strftime("%Y%m%d")

    def by_pykrx(code):
        from pykrx import stock
        d = stock.get_market_trading_volume_by_date(fromd, end.strftime("%Y%m%d"), code)
        if d is None or not len(d):
            return {}
        fc = next((c for c in d.columns if "외국인" in c), None)
        ic = next((c for c in d.columns if "기관" in c), None)
        if not (fc and ic):
            return {}
        return {pd.Timestamp(i): (np.nan, float(r[ic]), float(r[fc])) for i, r in d.iterrows()}

    def by_mobile(code):
        import requests
        rows, biz = {}, end.strftime("%Y%m%d")
        size = MOBILE_SIZE[0]
        while len(rows) < days and time.time() - t0 < BUDGET:
            r = requests.get(f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize={size}&bizdate={biz}",
                             headers={**scan.UA, "Referer": "https://m.stock.naver.com/"}, timeout=10)
            if code == "005930" and not rows:
                log(f"    모바일 pageSize={size} 상태 {r.status_code} · {r.text[:200]!r}")
            if r.status_code != 200:
                if size > 25 and not rows:
                    size = MOBILE_SIZE[0] = 25 if size == 60 else 60
                    continue
                break
            try:
                j = r.json()
            except Exception:
                break
            if isinstance(j, dict):
                j = next((v for v in j.values() if isinstance(v, list)), [])
            new = 0
            for it in j:
                ks = {k.lower(): k for k in it}
                dk = next((ks[k] for k in ks if "bizdate" in k), None)
                fk = next((ks[k] for k in ks if "foreign" in k and "pure" in k), None)
                ok_ = next((ks[k] for k in ks if "organ" in k and "pure" in k), None)
                if not (dk and fk and ok_):
                    if code == "005930":
                        log(f"    모바일 키 안 맞음: {list(it)[:15]}")
                    return rows
                d = pd.Timestamp(str(it[dk])[:8])
                if d not in rows:
                    new += 1
                rows[d] = (np.nan, _num(str(it[ok_])), _num(str(it[fk])))
            if not new:
                break
            biz = (min(rows) - pd.Timedelta(days=1)).strftime("%Y%m%d")
            time.sleep(0.05)
        return rows

    def by_pc(code):
        rows = {}
        for p in range(1, pages + 1):
            if time.time() - t0 > BUDGET:
                break
            got = None
            for k in range(2):
                try:
                    got = _frgn_page(code, p)
                    if got:
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            if not got:
                if code == "005930" and p == 1:
                    try:
                        r = scan._http(f"https://finance.naver.com/item/frgn.naver?code={code}&page=1",
                                       headers={"Referer": f"https://finance.naver.com/item/main.naver?code={code}"})
                        html = r.content.decode("euc-kr", "ignore")
                        i = html.find("2026.")
                        i = i if i >= 0 else html.find("type2")
                        log(f"    PC 상태 {r.status_code} · 길이 {len(html)} · 날짜 위치 {i}")
                        log("    PC 조각: " + re.sub(r"\s+", " ", html[max(0, i - 600):i + 900]))
                    except Exception as e:
                        log("    PC 조각 실패", type(e).__name__)
                break
            rows.update(got)
        return rows

    src = None
    for name, fn in (("pykrx", by_pykrx), ("네이버모바일", by_mobile), ("네이버PC", by_pc)):
        t1 = time.time()
        try:
            got = fn("005930")
        except Exception as e:
            log(f"수급 시험 [{name}] 오류 {type(e).__name__}: {str(e)[:120]}")
            continue
        span = f"{min(got).date()}~{max(got).date()}" if got else "-"
        log(f"수급 시험 [{name}] 삼성전자 {len(got)}일 ({span}) · {time.time() - t1:.1f}초")
        if len(got) > 200:
            src = (name, fn)
            break
    if src is None:
        log("수급: 되는 경로 없음 — 일봉만 저장")
    else:
        log(f"수급 경로: {src[0]}")
        done = [0]

        def one(code):
            try:
                return code, src[1](code)
            except Exception:
                fails[0] += 1
                return code, {}

        with ThreadPoolExecutor(4 if src[0] == "pykrx" else 6) as ex:
            for code, rows in ex.map(one, list(px)):
                flow[code] = rows
                done[0] += 1
                if done[0] % 10 == 0:
                    log(f"  수급 {done[0]}/{len(px)}종목 · 실패 {fails[0]} · {time.time() - t0:.0f}초")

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
    meta = pd.DataFrame(uni)
    meta["years"] = [",".join(map(str, member.get(c, []))) for c in meta.code]
    meta.to_csv(scan.STATE / "large_meta.csv", index=False)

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
