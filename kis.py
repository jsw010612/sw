"""
한국투자증권 Open API 클라이언트 (국내주식)
- 주소·거래코드(tr_id)는 한국투자 공식 예제(github.com/koreainvestment/open-trading-api)와 같게 맞춤
- 증권사 정책이 바뀌면 이 파일만 고치면 됨 (나머지 코드는 아래 함수 이름만 씀)
"""
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

URL = {"real": "https://openapi.koreainvestment.com:9443",
       "demo": "https://openapivts.koreainvestment.com:29443"}
TOKEN_FILE = Path(__file__).resolve().parent / "data" / "token_{mode}.json"


BUSY = ("EGW00201", "EGW00215")   # 초당 거래건수 초과 → 잠깐 쉬고 다시


class KISError(Exception):
    pass


def tick(price):
    """호가 단위 (2023년 개편 기준, 코스피·코스닥 동일)"""
    p = price
    if p < 2000: return 1
    if p < 5000: return 5
    if p < 20000: return 10
    if p < 50000: return 50
    if p < 200000: return 100
    if p < 500000: return 500
    return 1000


def round_tick(price, up=False):
    t = tick(price)
    q = int(price // t) * t
    if up and q < price:
        q += t
    return int(q)


class KIS:
    def __init__(self, mode="demo", sleep=None):
        if mode not in URL:
            raise KISError("mode 는 demo 또는 real")
        self.mode = mode
        self.base = URL[mode]
        p = "" if mode == "real" else "PAPER_"
        self.key = os.getenv(f"KIS_{p}APP_KEY", "")
        self.secret = os.getenv(f"KIS_{p}APP_SECRET", "")
        self.cano = os.getenv(f"KIS_{p}ACCOUNT", "")
        self.prod = os.getenv(f"KIS_{p}ACCOUNT_PRODUCT", "01")
        if not (self.key and self.secret and self.cano):
            raise KISError(f".env 에 {mode} 용 앱키·시크릿·계좌번호가 비어 있음")
        self.sleep = sleep if sleep is not None else (0.08 if mode == "real" else 0.6)
        self._token = None
        self._last = 0.0

    # ---------------- 공통 ----------------
    def _tr(self, real_id):
        """모의투자는 거래코드 맨 앞 T/J/C 를 V 로 (공식 예제와 같은 규칙)"""
        if self.mode == "demo" and real_id[0] in "TJC":
            return "V" + real_id[1:]
        return real_id

    def _cached_token(self, f):
        try:
            d = json.loads(f.read_text())
            if datetime.fromisoformat(d["exp"]) > datetime.now() + timedelta(minutes=30) and d.get("key") == self.key[-6:]:
                return d["token"]
        except Exception:
            pass
        return None

    def token(self):
        if self._token:
            return self._token
        f = Path(str(TOKEN_FILE).format(mode=self.mode))
        self._token = self._cached_token(f)
        if self._token:
            return self._token
        # 토큰 발급은 1분에 1번만 되므로, 동시에 도는 다른 작업과 겹치지 않게 잠그고 다시 확인
        f.parent.mkdir(exist_ok=True)
        lk = open(f.with_suffix(".lock"), "w")
        try:
            try:
                import fcntl
                fcntl.flock(lk, fcntl.LOCK_EX)
            except Exception:
                pass
            self._token = self._cached_token(f)
            if self._token:
                return self._token
            return self._issue(f)
        finally:
            lk.close()

    def _issue(self, f):
        r = requests.post(f"{self.base}/oauth2/tokenP", timeout=15,
                          data=json.dumps({"grant_type": "client_credentials", "appkey": self.key, "appsecret": self.secret}),
                          headers={"content-type": "application/json"})
        if r.status_code != 200:
            raise KISError(f"토큰 발급 실패 {r.status_code} {r.text[:200]}")
        j = r.json()
        self._token = j["access_token"]
        exp = j.get("access_token_token_expired") or (datetime.now() + timedelta(hours=23)).strftime("%Y-%m-%d %H:%M:%S")
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fp:
            fp.write(json.dumps({"token": self._token, "exp": exp.replace(" ", "T"), "key": self.key[-6:]}))
        os.replace(tmp, f)                     # 쓰는 도중의 파일을 다른 작업이 읽지 않게 한 번에 바꿈
        return self._token

    def _call(self, method, path, tr_id, params=None, body=None, tr_cont="", retry=3):
        k, busy, fresh = 0, 0, False
        while k < retry:
            wait = self.sleep - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            h = {"content-type": "application/json; charset=utf-8", "authorization": f"Bearer {self.token()}",
                 "appkey": self.key, "appsecret": self.secret, "tr_id": tr_id, "custtype": "P", "tr_cont": tr_cont}
            try:
                if method == "GET":
                    r = requests.get(self.base + path, headers=h, params=params, timeout=15)
                else:
                    r = requests.post(self.base + path, headers=h, data=json.dumps(body), timeout=15)
            except requests.RequestException as e:
                if k == retry - 1:
                    raise KISError(f"통신 오류 {e!r}")
                time.sleep(1 + k)
                k += 1
                continue
            if r.status_code == 200:
                j = r.json()
                if j.get("rt_cd") == "0":
                    return j, r.headers
                msg = f"{j.get('msg_cd')} {j.get('msg1')}"
                if any(c in msg for c in BUSY) and busy < 8:
                    busy += 1
                    time.sleep(0.5 * busy)
                    continue
                raise KISError(msg)
            txt = r.text[:300]
            # 초당 호출 한도 초과 (앱 한도 EGW00201 · 계좌 원장 한도 EGW00215):
            # 요청이 처리되지 않은 것이라 다시 보내도 안전 (주문 포함, 최대 8번, 점점 길게 쉼)
            if any(c in txt for c in BUSY) and busy < 8:
                busy += 1
                time.sleep(0.5 * busy)
                continue
            # 토큰 만료·무효면 새로 받아 한 번 더 (접수 전 거절이라 주문도 다시 보내도 안전)
            if (r.status_code == 401 or "EGW00123" in txt or "EGW00121" in txt) and not fresh:
                fresh = True
                self._token = None
                Path(str(TOKEN_FILE).format(mode=self.mode)).unlink(missing_ok=True)
                continue
            if r.status_code in (500, 502, 503) and k < retry - 1:
                time.sleep(1 + k)
                k += 1
                continue
            raise KISError(f"HTTP {r.status_code} {txt[:200]}")
        raise KISError("재시도 초과")

    # ---------------- 시세 ----------------
    def price(self, code):
        """현재가: 현재가·시가·고가·저가·누적거래량·전일종가·상한가"""
        j, _ = self._call("GET", "/uapi/domestic-stock/v1/quotations/inquire-price", "FHKST01010100",
                          {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code})
        o = j["output"]
        f = lambda k: float(o.get(k) or 0)
        return dict(price=f("stck_prpr"), open=f("stck_oprc"), high=f("stck_hgpr"), low=f("stck_lwpr"),
                    volume=f("acml_vol"), prev_close=f("stck_sdpr") or f("stck_prpr") - f("prdy_vrss"),
                    upper=f("stck_mxpr"), lower=f("stck_llam"), name=o.get("hts_kor_isnm", ""),
                    # 거래정지: 임시정지 Y 또는 종목상태 58 (병합·분할·공시 등으로 매매 정지)
                    halt=(o.get("temp_stop_yn") == "Y" or o.get("iscd_stat_cls_code") == "58"))

    def daily(self, code, days=150):
        """일봉 (수정주가) 오래된 날짜 → 최근 순. 한 번에 100개라 나눠 받음"""
        out, end = {}, datetime.now()
        while len(out) < days:
            start = end - timedelta(days=140)
            j, _ = self._call("GET", "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice", "FHKST03010100",
                              {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code,
                               "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": end.strftime("%Y%m%d"),
                               "FID_PERIOD_DIV_CODE": "D", "FID_ORG_ADJ_PRC": "0"})
            rows = [x for x in (j.get("output2") or []) if x.get("stck_bsop_date")]
            if not rows:
                break
            for x in rows:
                out[x["stck_bsop_date"]] = dict(date=x["stck_bsop_date"], open=float(x["stck_oprc"]), high=float(x["stck_hgpr"]),
                                                low=float(x["stck_lwpr"]), close=float(x["stck_clpr"]), volume=float(x["acml_vol"]),
                                                lock=(x.get("flng_cls_code") or "00"))   # 01 권리락 02 배당락 03 분배락 04 권배락 05 중간배당락 06·07 권리+배당락
            oldest = min(x["stck_bsop_date"] for x in rows)
            end = datetime.strptime(oldest, "%Y%m%d") - timedelta(days=1)
        return [out[k] for k in sorted(out)][-days:]

    def minute_bars(self, code, until="153000"):
        """오늘 1분봉 (until 시각까지 최근 30개). 반환: [{t:'HHMMSS', o,h,l,c,v}] 오래된 순"""
        j, _ = self._call("GET", "/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice", "FHKST03010200",
                          {"FID_ETC_CLS_CODE": "", "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code,
                           "FID_INPUT_HOUR_1": until, "FID_PW_DATA_INCU_YN": "N"})
        today = datetime.now().strftime("%Y%m%d")
        out = []
        for x in j.get("output2") or []:
            if not x.get("stck_cntg_hour") or (x.get("stck_bsop_date") and x["stck_bsop_date"] != today):
                continue
            out.append(dict(t=x["stck_cntg_hour"], o=float(x.get("stck_oprc") or 0), h=float(x.get("stck_hgpr") or 0),
                            l=float(x.get("stck_lwpr") or 0), c=float(x.get("stck_prpr") or 0), v=float(x.get("cntg_vol") or 0)))
        return sorted(out, key=lambda r: r["t"])

    def is_open_day(self, day=None):
        """오늘 장 여는 날인지 (휴장일 API는 실전만 됨 → 모의는 주말만 거름)"""
        d = day or datetime.now()
        if d.weekday() >= 5:
            return False
        if self.mode != "real":
            return True
        try:
            j, _ = self._call("GET", "/uapi/domestic-stock/v1/quotations/chk-holiday", "CTCA0903R",
                              {"BASS_DT": d.strftime("%Y%m%d"), "CTX_AREA_NK": "", "CTX_AREA_FK": ""})
            for x in j.get("output") or []:
                if x.get("bass_dt") == d.strftime("%Y%m%d"):
                    return x.get("opnd_yn") == "Y"
        except KISError:
            pass
        return True

    # ---------------- 계좌 ----------------
    def balance(self):
        """보유 종목 + 예수금·총평가"""
        holds, summary, fk, nk, cont = {}, {}, "", "", ""
        for _ in range(10):
            j, h = self._call("GET", "/uapi/domestic-stock/v1/trading/inquire-balance", self._tr("TTTC8434R"),
                              {"CANO": self.cano, "ACNT_PRDT_CD": self.prod, "AFHR_FLPR_YN": "N", "OFL_YN": "",
                               "INQR_DVSN": "02", "UNPR_DVSN": "01", "FUND_STTL_ICLD_YN": "N", "FNCG_AMT_AUTO_RDPT_YN": "N",
                               "PRCS_DVSN": "00", "CTX_AREA_FK100": fk, "CTX_AREA_NK100": nk}, tr_cont=cont)
            for x in j.get("output1") or []:
                q = int(float(x.get("hldg_qty") or 0))
                if q > 0:
                    holds[x["pdno"]] = dict(qty=q, avg=float(x.get("pchs_avg_pric") or 0), price=float(x.get("prpr") or 0),
                                            name=x.get("prdt_name", ""), sellable=int(float(x.get("ord_psbl_qty") or 0)))
            s = (j.get("output2") or [{}])[0]
            summary = dict(cash=float(s.get("dnca_tot_amt") or 0), d2_cash=float(s.get("prvs_rcdl_excc_amt") or 0),
                           stock=float(s.get("scts_evlu_amt") or 0), total=float(s.get("tot_evlu_amt") or 0))
            if h.get("tr_cont") in ("F", "M"):
                fk, nk, cont = j.get("ctx_area_fk100", ""), j.get("ctx_area_nk100", ""), "N"
            else:
                break
        return holds, summary

    def buyable_cash(self, code, price):
        """이 가격에 살 수 있는 금액 (미수 없이)"""
        j, _ = self._call("GET", "/uapi/domestic-stock/v1/trading/inquire-psbl-order", self._tr("TTTC8908R"),
                          {"CANO": self.cano, "ACNT_PRDT_CD": self.prod, "PDNO": code, "ORD_UNPR": str(int(price)),
                           "ORD_DVSN": "00", "CMA_EVLU_AMT_ICLD_YN": "N", "OVRS_ICLD_YN": "N"})
        return float(j["output"].get("nrcvb_buy_amt") or j["output"].get("ord_psbl_cash") or 0)

    # ---------------- 주문 ----------------
    def order(self, side, code, qty, price=None):
        """side: buy/sell · price 없으면 시장가. 반환: 주문번호"""
        if qty <= 0:
            raise KISError("수량 0")
        tr = {"buy": "TTTC0012U", "sell": "TTTC0011U"}[side]
        body = {"CANO": self.cano, "ACNT_PRDT_CD": self.prod, "PDNO": code,
                "ORD_DVSN": "01" if price is None else "00", "ORD_QTY": str(int(qty)),
                "ORD_UNPR": "0" if price is None else str(int(price)), "EXCG_ID_DVSN_CD": "KRX",
                "SLL_TYPE": "01" if side == "sell" else "", "CNDT_PRIC": ""}
        j, _ = self._call("POST", "/uapi/domestic-stock/v1/trading/order-cash", self._tr(tr), body=body, retry=1)
        return dict(odno=j["output"].get("ODNO", ""), org=j["output"].get("KRX_FWDG_ORD_ORGNO", ""))

    def cancel(self, odno, org):
        """남은 수량 전부 취소"""
        body = {"CANO": self.cano, "ACNT_PRDT_CD": self.prod, "KRX_FWDG_ORD_ORGNO": org, "ORGN_ODNO": odno,
                "ORD_DVSN": "00", "RVSE_CNCL_DVSN_CD": "02", "ORD_QTY": "0", "ORD_UNPR": "0",
                "QTY_ALL_ORD_YN": "Y", "EXCG_ID_DVSN_CD": "KRX"}
        self._call("POST", "/uapi/domestic-stock/v1/trading/order-rvsecncl", self._tr("TTTC0013U"), body=body, retry=1)

    def today_fills(self):
        """오늘 체결 내역: [{code, side, qty, price, odno}]"""
        d = datetime.now().strftime("%Y%m%d")
        j, _ = self._call("GET", "/uapi/domestic-stock/v1/trading/inquire-daily-ccld", self._tr("TTTC0081R"),
                          {"CANO": self.cano, "ACNT_PRDT_CD": self.prod, "INQR_STRT_DT": d, "INQR_END_DT": d,
                           "SLL_BUY_DVSN_CD": "00", "PDNO": "", "CCLD_DVSN": "01", "INQR_DVSN": "00", "INQR_DVSN_1": "",
                           "INQR_DVSN_3": "00", "ORD_GNO_BRNO": "", "ODNO": "", "EXCG_ID_DVSN_CD": "KRX",
                           "CTX_AREA_FK100": "", "CTX_AREA_NK100": ""})
        out = []
        for x in j.get("output1") or []:
            q = int(float(x.get("tot_ccld_qty") or 0))
            if q > 0:
                out.append(dict(code=x.get("pdno"), side="sell" if x.get("sll_buy_dvsn_cd") == "01" else "buy", qty=q,
                                price=float(x.get("avg_prvs") or 0), odno=x.get("odno")))
        return out
