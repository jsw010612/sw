"""1시간봉 구름 눌림목 단타 – 조합 백테스트 실행기.

모드
  presets : 추천 프리셋 5개
  ofat    : 가장 좋은 프리셋에서 조건을 하나씩만 바꿔 보기
  random  : 조건 공간에서 무작위 조합 N개
  all     : presets → ofat → random → 상위 조합 다듬기(refine)

과적합 확인: 기간을 앞 70%(학습) / 뒤 30%(검증)로 나눠, 순위는 학습 구간으로만 매기고 검증 성적을 옆에 표시.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data
import engine as E

ROOT = Path(__file__).parent
RES = ROOT / "results"

CANDS = json.loads((ROOT / "candidates.json").read_text(encoding="utf-8")) if (ROOT / "candidates.json").exists() else {}
for _k, _v in CANDS.items():
    CANDS[_k] = dict(E.DEFAULT, **_v)

_PS: list = []      # 종목별 사전계산 (fork로 공유)
_SPLIT = None       # 학습/검증 경계 시각
_VALUES: dict = {}  # 종목별 거래대금 (포트폴리오 우선순위)


def _eval(item):
    name, cfg = item
    tr_tr, tr_te = [], []
    sym_pos = 0
    sym_n = 0
    for label, P in _PS:
        k = int(np.searchsorted(P["index"].values, np.datetime64(_SPLIT.tz_convert("UTC").tz_localize(None))))
        a = E.simulate(P, cfg, 0, k)
        b = E.simulate(P, cfg, k, P["n"])
        tr_tr += a
        tr_te += b
        if a or b:
            sym_n += 1
            if sum(t[2] for t in a + b) > 0:
                sym_pos += 1
    s_tr, s_te, s_all = E.stats(tr_tr), E.stats(tr_te), E.stats(tr_tr + tr_te)
    allt = tr_tr + tr_te
    reasons = pd.Series([t[4] for t in allt]).value_counts().to_dict() if allt else {}
    kinds = {}
    for kname in ("터치", "복귀", "돌파", "랜덤"):
        sub = [t for t in allt if t[5] == kname]
        if sub:
            st = E.stats(sub)
            kinds[kname] = f"{st['n']}건 승률{st['win']:.0f}% 평균{st['avg']:.2f}% PF{st['pf']:.2f}"
    row = dict(name=name, **{f"학습_{k}": v for k, v in s_tr.items()}, **{f"검증_{k}": v for k, v in s_te.items()},
               **{f"전체_{k}": v for k, v in s_all.items()},
               수익종목비율=round(sym_pos / sym_n * 100, 1) if sym_n else 0.0, 거래종목수=sym_n,
               진입별=json.dumps(kinds, ensure_ascii=False),
               청산사유=json.dumps(reasons, ensure_ascii=False), cfg=json.dumps(cfg, ensure_ascii=False))
    return row


def run_batch(items, workers):
    t0 = time.time()
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(_eval, items, chunksize=4), 1):
                rows.append(r)
                if i % 50 == 0:
                    print(f"  {i}/{len(items)} ({time.time() - t0:.0f}s)")
    else:
        rows = [_eval(x) for x in items]
    print(f"  완료 {len(items)}개, {time.time() - t0:.0f}s")
    return rows


def rank(df: pd.DataFrame, min_trades: int) -> pd.DataFrame:
    d = df.copy()
    d["순위점수"] = np.where(d["학습_n"] >= min_trades, d["학습_score"], -99)
    return d.sort_values("순위점수", ascending=False)


def ofat_items(base: dict, tag: str):
    items = []
    for key, vals in E.SPACE.items():
        for v in vals:
            if base.get(key) == v:
                continue
            items.append((f"{tag} → {key}={v}", dict(base, **{key: v})))
    return items


def random_items(n: int, seed: int, entry: str = "all"):
    rng = random.Random(seed)
    seen, items = set(), []
    tries = 0
    while len(items) < n and tries < n * 20:
        tries += 1
        cfg = dict(E.DEFAULT)
        for k, vals in E.SPACE.items():
            cfg[k] = rng.choice(vals)
        if entry != "all":
            cfg["entry"] = entry
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        items.append((f"랜덤#{len(items) + 1}", cfg))
    return items


# ───────────────────────── 파인 스크립트 설정으로 바꿔 보여주기 ─────────────────────────
def to_pine(cfg: dict) -> list[str]:
    htf = cfg["htf"]
    ma = {"off": "(이평 겹침 끔)", "60or120": "60 또는 120", "both": "60과 120 모두", "60": "60만", "120": "120만",
          "any3": "20·60·120 중 하나"}
    div = {"off": "끄기", "rsi": "RSI", "ppo": "PPO 히스토그램", "or": "RSI 또는 PPO", "and": "RSI 그리고 PPO"}
    ent = {"touch": "지지선 터치", "reclaim": "속임수 이탈 복귀", "both": "둘 다",
           "breakout": "1H 돌파 (파인 스크립트 미지원 – 파이썬 전용)", "random": "대조군"}.get(cfg.get("entry", "touch"), "?")
    sw = {"spanB": "선행B", "cloudbot": "구름 하단", "ma120": "120선", "any": "셋 중 아무거나"}[cfg.get("sweep_line", "cloudbot")]
    return [
        f"- 진입 방식: {ent}",
        f"- (돌파) 직전 {cfg.get('brk_n')}봉 최고가 돌파, 거래량 ×{cfg.get('brk_vol')}, 손절 {cfg.get('brk_stop')} / "
        f"시장 필터 {cfg.get('mkt', 'off')}",
        f"- (복귀) 아래 지지선 {sw}, 닿음 허용 {cfg.get('sweep_tol')}%, 이탈 최대 {cfg.get('reclaim_n')}봉, "
        f"최대 깊이 {cfg.get('max_depth')}%, 손절 {'속임수 저점 아래' if cfg.get('reclaim_stop') == 'sweep' else '지지선 종가 재이탈'}",
        f"- 거래량: 신호봉 > 20봉평균×{cfg.get('vol_sig', 0)} ({'끔' if not cfg.get('vol_sig') else '켬'}), "
        f"눌림 거래량 감소 {'켬' if cfg['vol_dry'] else '끔'}, 이탈 구간 거래량 적음 {'켬' if cfg.get('vol_break_low') else '끔'}, "
        f"구름 두께 최소 {cfg.get('min_cloud', 0)}%",
        f"- 일봉 종가 > 일봉 이평: {'켬 (' + ('20' if 'd_ma20' in htf else '60') + ')' if ('d_ma' in htf) else '끔'}",
        f"- 일봉 구름 상단 위: {'켬' if 'cloud' in htf else '끔'} / 4시간 60선 위: {'켬' if '4h' in htf else '끔'}",
        f"- 지지선 종류: {dict(spanA='선행A', kijun='기준선', cloudtop='구름 상단')[cfg['sup']]}, 안착 봉 수 {cfg['above_n']}, "
        f"양운 {'켬' if cfg['bull_cloud'] else '끔'}, 기준선 하락 아님 {'켬' if cfg['kj_flat'] else '끔'}, 터치 {cfg['touch_pct']}%",
        f"- 이평 겹침: {ma[cfg['ma_conf']]} / 거리 {cfg['ma_conf_pct']}% / 정배열 {'켬' if cfg['ma_align'] else '끔'}",
        f"- 다이버전스: {div[cfg['div_mode']]} / {'히든만' if cfg['div_type'] == 'hidden' else '히든+일반'}",
        f"- RSI 상한 {cfg['rsi_max']:g}, RSI 고개 듦 {'켬' if cfg['rsi_turn'] else '끔'}, 히스토 상승 {'켬' if cfg['hist_up'] else '끔'}, "
        f"신호봉 { {'none': '없음', 'bull': '양봉', 'break': '전봉 고가 돌파'}[cfg['trig']] }, "
        f"거래량 감소 {'켬' if cfg['vol_dry'] else '끔'}, 09시 제외 {'켬' if cfg['skip_first'] else '끔'}",
        f"- 손절: {dict(sup='지지선 종가 이탈', divlow='다이버전스 저점', fixed='고정 %', atr='ATR')[cfg['stop']]}, 최대 {cfg['max_stop']}%",
        f"- 1차 익절: {dict(off='끄기', swing='직전 고점', R='R 배수', pct='고정 %')[cfg['tp1']]}, R {cfg['tp1_r']}, 비율 {cfg['tp1_qty']}%",
        f"- 상위 이평 목표: {dict(off='끄기', h4_60='4H 60선', h4_120='4H 120선', d60='1D 60선', d120='1D 120선', nearest='가장 가까운 상위 이평')[cfg['fin']]}",
        f"- 약세 다이버 청산 {'켬' if cfg['ex_bear'] else '끔'}, 4H 과매수 {'켬' if cfg['ex_4hob'] else '끔'}, 1H 과매수 {'켬' if cfg['ex_1hob'] else '끔'}, "
        f"추적 {dict(off='끄기', spanA='선행A 이탈', kijun='기준선 이탈', ma20='20선 이탈')[cfg['trail']]}, 시간손절 {cfg['time_stop']}봉",
    ]


def fmt_table(df: pd.DataFrame, top: int) -> str:
    cols = ["name", "학습_n", "학습_win", "학습_avg", "학습_pf", "학습_mdd", "검증_n", "검증_win", "검증_avg", "검증_pf",
            "전체_total", "수익종목비율", "전체_hold"]
    head = ["조합", "학습 거래", "승률%", "평균%", "PF", "MDD%", "검증 거래", "승률%", "평균%", "PF", "전체 누적%", "수익종목%", "평균보유(봉)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.head(top).iterrows():
        vals = []
        for c in cols:
            v = r[c]
            vals.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(all_df: pd.DataFrame, n_syms: int, split, min_trades: int, scalp_hold: float = 14):
    RES.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    all_df.to_csv(RES / f"runs_{stamp}.csv", index=False, encoding="utf-8-sig")
    r = rank(all_df, min_trades)
    robust = r[(r["학습_n"] >= min_trades) & (r["검증_n"] >= max(10, min_trades // 3)) & (r["학습_pf"] > 1.2) & (r["검증_pf"] > 1.1)]
    md = [f"# 1시간봉 구름 눌림목 단타 백테스트 ({stamp})", "",
          f"- 종목 {n_syms}개, 학습/검증 경계: {split:%Y-%m-%d}",
          f"- 비용: 수수료 한쪽 {E.FEE * 100:.3f}%, 매도세 {E.TAX * 100:.2f}%, 슬리피지 한쪽 {E.SLIP * 100:.2f}%",
          f"- 순위: 학습 구간 점수(평균수익÷표준편차×√거래수), 학습 거래 {min_trades}건 미만 제외",
          f"- 누적%/MDD는 거래마다 자금 30% 투입 가정으로 단순 계산 (종목 간 동시 보유 무시)", "",
          "## 프리셋 · 고정 후보", fmt_table(r[r["name"].isin(list(E.PRESETS) + list(CANDS))], 20), "",
          "## 전체 순위 TOP 20", fmt_table(r, 20), "",
          "## 진입 방식별 TOP 10",
          *sum([[f"### {lab}", fmt_table(r[r["cfg"].str.contains(f'"entry": "{key}"')], 10), ""]
                for key, lab in (("touch", "터치"), ("reclaim", "속임수 복귀"), ("both", "둘 다"), ("breakout", "1H 돌파"))], []),
          "## 🛡 안정권 순위 TOP 15 (학습·검증 중 낮은 PF 기준, 검증 거래 30건 이상, 평균 보유 3주 이하)",
          fmt_table(r[(r["학습_n"] >= min_trades) & (r["검증_n"] >= 30) & (r["전체_hold"] <= 105)]
                    .assign(_m=lambda x: np.minimum(x["학습_pf"], x["검증_pf"]))
                    .sort_values(["_m", "전체_n"], ascending=False), 15), "",
          f"## ⚡ 단타 순위 TOP 15 (평균 보유 ≤ {scalp_hold:g}봉 ≈ {scalp_hold / 7:.0f}거래일)",
          fmt_table(r[(r["전체_hold"] <= scalp_hold) & (r["학습_n"] >= min_trades)], 15), "",
          f"### 단타 중 학습·검증 둘 다 PF>1.1",
          fmt_table(r[(r["전체_hold"] <= scalp_hold) & (r["학습_n"] >= min_trades) & (r["검증_n"] >= 10)
                      & (r["학습_pf"] > 1.1) & (r["검증_pf"] > 1.1)], 15) or "_없음_", "",
          "## 학습·검증 둘 다 괜찮은 조합 (PF 학습>1.2, 검증>1.1)",
          fmt_table(robust, 20) if len(robust) else "_없음 – 조건을 더 풀거나 종목을 늘려 보세요_", ""]
    best = (robust if len(robust) else r).head(3)
    for i, (_, row) in enumerate(best.iterrows(), 1):
        cfg = json.loads(row["cfg"])
        md += [f"## 추천 {i}: {row['name']}", f"진입 방식별: {row['진입별']}", f"청산 사유: {row['청산사유']}", "", "트레이딩뷰 '직접 설정'에 넣을 값:", *to_pine(cfg), ""]
    text = "\n".join(md)
    (RES / f"report_{stamp}.md").write_text(text, encoding="utf-8")
    (RES / "latest_report.md").write_text(text, encoding="utf-8")
    (RES / "best_configs.json").write_text(
        json.dumps([json.loads(x) for x in best["cfg"]], ensure_ascii=False, indent=2), encoding="utf-8")
    print(text[:3000])


def run_diagnose(args):
    import diagnose as D
    targets = {k: E.PRESETS[k] for k in ("① 기본 정석", "④ 추세 강화", "⑥ 속임수 복귀", "⑨ 터치+복귀 둘 다",
                                         "⑩ 1H 돌파", "⑪ 1H 돌파+거래량", "⑫ 1H 돌파 + #1283 매도")}
    targets.update(CANDS)
    print("▶ 기준선(상승 추세의 아무 봉) 측정")
    base = D.baseline_quality(_PS, _SPLIT)
    b_tr, b_te = D.summarize_fwd(base[~base["검증"]]), D.summarize_fwd(base[base["검증"]])
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    md = [f"# 매수 vs 매도 진단 ({stamp})", "",
          f"- 종목 {len(_PS)}개, 학습/검증 경계 {_SPLIT.tz_convert(data.TZ):%Y-%m-%d}",
          "- 수익%는 모두 비용(수수료·매도세·슬리피지) 뺀 값, 신호 다음 봉 시가 매수",
          "- 기준선 = 일봉 60선 위 + 1시간 구름 위인 아무 봉(5봉마다)에서 샀을 때",
          f"- 같은 자리 중복을 막으려고 {D.SIG_GAP}봉 안의 신호는 하나로 셈", ""]
    # ── 대조군: 같은 매도 규칙, 진입만 '상승 추세의 아무 봉' (시드 5개) ──
    md += ["## 대조군 – 진입 조건이 의미가 있나?",
           "후보의 매도 규칙은 그대로, 진입만 '일봉 60선 위 + 1시간 구름 위인 아무 봉'(봉마다 3% 확률)으로 바꿔 5번 돌림.",
           "후보가 대조군보다 확실히 나아야 진입 조건이 쓸모 있음.", ""]
    ctrl_items = []
    for cname, ccfg in CANDS.items():
        ctrl_items.append((f"{cname} (실제 진입)", ccfg))
        for sd in range(1, 6):
            ctrl_items.append((f"{cname} → 대조군 시드{sd}", dict(ccfg, entry="random", rand_seed=sd, rand_p=0.03)))
    if ctrl_items:
        print("▶ 대조군")
        cdf = pd.DataFrame(run_batch(ctrl_items, args.workers))
        order = {nm: i for i, (nm, _) in enumerate(ctrl_items)}
        cdf = cdf.sort_values("name", key=lambda x: x.map(order))
        md += [fmt_table(cdf, len(cdf)), ""]
        for cname in CANDS:
            real = cdf[cdf["name"] == f"{cname} (실제 진입)"].iloc[0]
            ctr = cdf[cdf["name"].str.startswith(f"{cname} → 대조군")]
            md.append(f"- {cname}: 실제 진입 평균 {real['전체_avg']:.2f}% / PF 학습 {real['학습_pf']:.2f}·검증 {real['검증_pf']:.2f}"
                      f"  vs  대조군 평균 {ctr['전체_avg'].mean():.2f}% / PF 학습 {ctr['학습_pf'].mean():.2f}·검증 {ctr['검증_pf'].mean():.2f}"
                      f" (대조군 5개 중 실제보다 전체 평균이 높은 것 {int((ctr['전체_avg'] >= real['전체_avg']).sum())}개)")
        md.append("")

    for ti, (name, cfg) in enumerate(targets.items()):
        print(f"▶ 진단: {name}")
        df = D.entry_quality(_PS, cfg, _SPLIT)
        md += [f"## {name}", ""]
        if len(df) < 5:
            md += ["_신호가 너무 적어 진단 불가_", ""]
            continue
        s_tr, s_te = D.summarize_fwd(df[~df["검증"]]), D.summarize_fwd(df[df["검증"]])
        md += ["### 1) 매수 자리 품질 (매도 규칙 없이 N봉 보유)",
               D.fwd_md([("신호 · 학습", s_tr), ("신호 · 검증", s_te), ("아무 봉 · 학습", b_tr), ("아무 봉 · 검증", b_te)]), ""]
        rt = D.race_table(df)
        md += ["### 2) 단순 목표/손절 (먼저 닿는 쪽, 최대 70봉) – 학습 평균 상위 6", D.race_md(rt), ""]
        cur_name = f"{name} · 현재 매도"
        variants = D.exit_variants(cfg, args.n_exit, args.seed + ti)
        desc = {f"{name} · 매도#{i + 1}": nm.replace("매도변형 ", "") for i, (nm, _) in enumerate(variants)}
        items = [(cur_name, cfg)] + [(f"{name} · 매도#{i + 1}", c) for i, (_, c) in enumerate(variants)]
        rdf = rank(pd.DataFrame(run_batch(items, args.workers)), max(10, args.min_trades // 2))
        cur = rdf[rdf["name"] == cur_name].iloc[0]
        others = rdf[rdf["name"] != cur_name]
        best = others.iloc[0] if len(others) else None
        md += ["### 3) 매도 규칙만 바꿔 보기 – 학습 점수 상위 5 (+현재)",
               fmt_table(pd.concat([others.head(5), rdf[rdf["name"] == cur_name]]), 6), ""]
        for _, r in others.head(3).iterrows():
            md.append(f"- {r['name']}: {desc.get(r['name'], '')}")
        md += ["", "### 판정", *D.verdict(s_tr, s_te, b_tr, b_te, cur, best), ""]
    text = "\n".join(md)
    RES.mkdir(exist_ok=True)
    (RES / f"diagnose_{stamp}.md").write_text(text, encoding="utf-8")
    (RES / "diagnose_latest.md").write_text(text, encoding="utf-8")
    print(text[:4000])


PS_KEYS = ["mkt", "htf", "bull_cloud", "rs_min", "ext_max", "d_ext_max", "base_tight", "close_pos",
           "brk_n", "brk_vol", "brk_stop", "vol_sig", "trig", "skip_first",
           "max_stop", "tp1", "tp1_r", "tp1_qty", "fin", "trail", "time_stop"]


def _pf_eval(item):
    import portfolio as PF
    name, cfg, max_pos = item
    trades, closes = PF.collect(_PS, cfg, _VALUES)
    res = PF.run(trades, closes, max_pos, _SPLIT.tz_convert(data.TZ))
    if res is None:
        return name, cfg, None
    return name, cfg, res[0]


def run_psearch(args):
    """계좌(포트폴리오) 결과로 직접 탐색: 메인 후보 기준 한 가지씩 바꾸기 + 무작위 조합."""
    base_name = next(iter(CANDS))
    base = CANDS[base_name]
    rng = random.Random(args.seed)
    items = [(f"기준: {base_name}", base, args.max_pos)]
    for k in PS_KEYS:
        for v in E.SPACE[k]:
            if base.get(k) != v:
                items.append((f"기준 → {k}={v}", dict(base, **{k: v}), args.max_pos))
    seen = set()
    while len(seen) < args.n_psearch:
        cfg = dict(base)
        for k in rng.sample(PS_KEYS, rng.randint(2, 6)):      # 2~6개 조건을 동시에 바꿈
            cfg[k] = rng.choice(E.SPACE[k])
        key = json.dumps({k: cfg[k] for k in PS_KEYS}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        diff = ", ".join(f"{k}={cfg[k]}" for k in PS_KEYS if cfg[k] != base.get(k))
        items.append((f"조합#{len(seen)}: {diff}", cfg, args.max_pos))
    print(f"▶ 계좌 기준 탐색 {len(items)}개 (동시 {args.max_pos}종목)")
    t0 = time.time()
    out = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_pf_eval, items, chunksize=2), 1):
            out.append(r)
            if i % 25 == 0:
                print(f"  {i}/{len(items)} ({time.time() - t0:.0f}s)")
    rows = []
    for name, cfg, o in out:
        if o is None:
            continue
        a, b = o.get("학습연환산", np.nan), o.get("검증연환산", np.nan)
        score = min(a, b) / max(abs(o["MDD"]), 5.0) if not (np.isnan(a) or np.isnan(b)) else -99
        rows.append(dict(조합=name, 점수=score, 연환산=o["연환산"], MDD=o["MDD"], 학습연환산=a, 검증연환산=b,
                         검증MDD=o.get("검증MDD", np.nan), 승률=o["승률"], 손익비=o["손익비"], 평균이익=o["평균이익"],
                         평균손실=o["평균손실"], 월평균거래=o["월평균거래"], 평균보유일=o["평균보유일"],
                         플러스월비율=o["플러스월비율"], 최악의달=o["최악의달"], cfg=json.dumps(cfg, ensure_ascii=False)))
    df = pd.DataFrame(rows).sort_values("점수", ascending=False)
    cols = ["조합", "점수", "연환산", "MDD", "학습연환산", "검증연환산", "검증MDD", "승률", "손익비", "평균이익", "평균손실",
            "월평균거래", "평균보유일", "플러스월비율", "최악의달"]

    def tbl(d, n):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in d.head(n).iterrows():
            lines.append("| " + " | ".join(str(r[c]) if c == "조합" else f"{r[c]:.2f}" for c in cols) + " |")
        return "\n".join(lines)

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    basef = df[df["조합"].str.startswith("기준:")]
    md = [f"# 계좌 기준 탐색 – 승률 올리기 ({stamp})", "",
          f"- 1,500만 원, 동시 {args.max_pos}종목, 종목 {len(_PS)}개, 학습/검증 경계 {_SPLIT.tz_convert(data.TZ):%Y-%m-%d}",
          f"- 점수 = min(학습 연환산, 검증 연환산) ÷ |MDD| (두 구간 다 좋고 낙폭 작을수록 높음)",
          f"- 손익비 = 평균 이익 ÷ 평균 손실 (거래당, 비용 포함)", "",
          "## 기준 (지금 메인 후보)", tbl(basef, 1), "",
          f"## 승률 {args.min_win:g}% 이상 중 TOP 20", tbl(df[df["승률"] >= args.min_win], 20), "",
          f"## 승률 {args.min_win:g}% 이상 + 손익비가 기준의 80% 이상 TOP 10",
          tbl(df[(df["승률"] >= args.min_win) & (df["손익비"] >= (basef["손익비"].iloc[0] * 0.8 if len(basef) else 0))], 10), "",
          "## 전체 TOP 20 (승률 무관)", tbl(df, 20), "",
          "## 조건 하나만 바꿨을 때 (승률·손익비 변화 보기)", tbl(df[df["조합"].str.startswith("기준 →")].sort_values("승률", ascending=False), 40)]
    text = "\n".join(md)
    RES.mkdir(exist_ok=True)
    (RES / f"psearch_{stamp}.md").write_text(text, encoding="utf-8")
    (RES / "psearch_latest.md").write_text(text, encoding="utf-8")
    top = df[df["승률"] >= args.min_win].head(5)
    (RES / "psearch_best.json").write_text(json.dumps({r["조합"]: json.loads(r["cfg"]) for _, r in top.iterrows()},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    df.drop(columns=["cfg"]).to_csv(RES / f"psearch_{stamp}.csv", index=False, encoding="utf-8-sig")
    print(text[:3000])


def run_portfolio(args):
    import portfolio as PF
    targets = {}
    for cname, ccfg in CANDS.items():
        for mf, lab in (("off", ""), ("ma20", " +시장20일선"), ("ma60", " +시장60일선")):
            targets[cname + lab] = dict(ccfg, mkt=mf)
    results, best = [], None
    for name, cfg in targets.items():
        print(f"▶ 포트폴리오: {name}")
        trades, closes = PF.collect(_PS, cfg, _VALUES)
        for n in (3, 5, 8, 10):
            res = PF.run(trades, closes, n, _SPLIT.tz_convert(data.TZ))
            if res is None:
                continue
            o, eq, monthly = res
            results.append((f"{name} · {n}종목", o))
            key = min(o.get("학습구간수익", -1e9), o.get("검증구간수익", -1e9)) / max(abs(o["MDD"]), 1)
            if best is None or key > best[0]:
                best = (key, f"{name} · {n}종목", monthly, eq)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    header = [f"# 포트폴리오 시뮬레이션 ({stamp})", "",
              f"- 시작 자금 {PF.CAPITAL:,}원, 종목 {len(_PS)}개, 학습/검증 경계 {_SPLIT.tz_convert(data.TZ):%Y-%m-%d}",
              "- 동시 보유 최대 N종목, 진입 시 평가금액÷N 투입, 같은 시각 신호는 거래대금 큰 종목 우선, 자리 없으면 건너뜀",
              "- 매일 종가로 평가한 MDD. 비용(수수료·매도세·슬리피지) 포함. 추가 입금 없음",
              "- 연환산·총수익률은 전체 기간, 학습/검증 구간 수익은 각 구간 시작 대비", ""]
    text = PF.report(results, best[1] if best else "-", best[2] if best else pd.Series(dtype=float), header)
    RES.mkdir(exist_ok=True)
    (RES / f"portfolio_{stamp}.md").write_text(text, encoding="utf-8")
    (RES / "portfolio_latest.md").write_text(text, encoding="utf-8")
    if best:
        best[3].to_csv(RES / "portfolio_best_equity.csv", encoding="utf-8-sig")
    print(text[:3000])


def main():
    global _PS, _SPLIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["presets", "ofat", "random", "all", "diagnose", "daily", "portfolio", "psearch"])
    ap.add_argument("--min-win", type=float, default=35.0, help="psearch: 계좌 승률 하한(%%)")
    ap.add_argument("--n-psearch", type=int, default=400, help="psearch: 랜덤 조합 개수")
    ap.add_argument("--max-pos", type=int, default=10, help="psearch: 동시 보유 종목 수")
    ap.add_argument("--scalp-hold", type=float, default=14, help="단타 순위: 평균 보유 봉 수 상한 (1시간봉 7개≈1일)")
    ap.add_argument("--n-exit", type=int, default=300, help="진단: 매도 규칙 변형 개수")
    ap.add_argument("--n-random", type=int, default=1500)
    ap.add_argument("--universe", default="scanner:200",
                    help="scanner:N = 스캐너 종목목록 시총 상위 N개 (+universe.txt), 또는 텍스트 파일 경로")
    ap.add_argument("--min-value", type=float, default=2e9,
                    help="최근 60일 하루 거래대금 중앙값 하한(원). 거래 적은 종목 제외 (기본 20억)")
    ap.add_argument("--split", type=float, default=0.7)
    ap.add_argument("--min-trades", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--refine-top", type=int, default=3)
    ap.add_argument("--entry", default="all", choices=["all", "touch", "reclaim", "both", "breakout"],
                    help="랜덤 탐색에서 진입 방식 고정")
    args = ap.parse_args()

    uni = data.read_universe(args.universe)
    print(f"종목 {len(uni)}개 데이터 받는 중...")
    idx_data = {}
    for mk in ("KS", "KQ"):
        try:
            idx_data[mk] = data.load_index(mk)
            print(f"  지수 {mk}: 일봉 {len(idx_data[mk])}개")
        except Exception as e:
            print(f"  지수 {mk} 실패: {e}")
            idx_data[mk] = None
    skipped = 0
    for code, name, hint in uni:
        h1, d1, sym = data.load(code, sym_hint=hint)
        time.sleep(0.2)
        if h1 is None:
            print(f"  ✗ {code} {name}: 데이터 없음")
            continue
        tail = d1.tail(60)
        value = float((tail["close"] * tail["volume"]).median()) if len(tail) else 0.0
        if value < args.min_value:
            skipped += 1
            print(f"  - {sym} {name}: 거래대금 {value / 1e8:.0f}억 < 기준, 제외 (데이터는 저장)")
            continue
        _PS.append((f"{code} {name}", E.prepare(h1, d1, idx_data.get(data.market_of(sym)))))
        _VALUES[f"{code} {name}"] = value
        print(f"  ✓ {sym} {name}: 1시간봉 {len(h1)}개, 거래대금 {value / 1e8:.0f}억")
    print(f"사용 종목 {len(_PS)}개 / 거래대금 미달 제외 {skipped}개")
    if not _PS:
        raise SystemExit("데이터를 하나도 못 받았습니다.")
    times = np.sort(np.concatenate([P["index"].values for _, P in _PS]))
    _SPLIT = pd.Timestamp(times[int(len(times) * args.split)]).tz_localize("UTC")

    if args.mode == "diagnose":
        run_diagnose(args)
        return
    if args.mode == "psearch":
        run_psearch(args)
        return
    if args.mode == "portfolio":
        run_portfolio(args)
        return
    if args.mode == "daily":
        import forward
        forward.run_forward(_PS, CANDS, RES, data.TZ)
        return

    rows = []
    if args.mode in ("presets", "ofat", "all"):
        print("▶ 프리셋 + 고정 후보")
        rows += run_batch(list(E.PRESETS.items()) + list(CANDS.items()), args.workers)
    if args.mode in ("ofat", "all"):
        r = rank(pd.DataFrame(rows), args.min_trades)
        bases = []
        for group in (["①", "②", "③", "④", "⑤"], ["⑥", "⑦", "⑧", "⑨"], ["⑩", "⑪", "⑫"]):
            sub = r[r["name"].str[0].isin(group)]
            if len(sub):
                bases.append(sub.iloc[0]["name"])
        for best_name in bases:
            print(f"▶ OFAT (기준: {best_name})")
            rows += run_batch(ofat_items(E.PRESETS[best_name], best_name), args.workers)
    if args.mode in ("random", "all"):
        print(f"▶ 랜덤 {args.n_random}개")
        rows += run_batch(random_items(args.n_random, args.seed, args.entry), args.workers)
    if args.mode == "all" and args.refine_top > 0:
        r = rank(pd.DataFrame(rows), args.min_trades)
        r = r[r["name"].str.startswith("랜덤")].head(args.refine_top)
        items = []
        for _, row in r.iterrows():
            items += ofat_items(json.loads(row["cfg"]), f"다듬기({row['name']})")
        if items:
            print(f"▶ 상위 {len(r)}개 다듬기 ({len(items)}개)")
            rows += run_batch(items, args.workers)

    write_report(pd.DataFrame(rows), len(_PS), _SPLIT.tz_convert(data.TZ), args.min_trades, args.scalp_hold)
    if args.mode == "all":
        run_portfolio(args)


if __name__ == "__main__":
    main()
