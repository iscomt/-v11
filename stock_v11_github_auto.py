# -*- coding: utf-8 -*-
from pathlib import Path
from datetime import date, timedelta, datetime
import re
import time
import numpy as np
import pandas as pd
import FinanceDataReader as fdr
from playwright.sync_api import sync_playwright

# =========================
# 설정
# =========================
MODE = "today"  # "today" | "walkforward"
MODEL_VERSION = "v11_research"

START_DATE = "2025-05-14"
# END_DATE는 walkforward에서 고정값을 쓰지 않고 최신 영업일로 자동 계산한다.
END_DATE = ""
TOP_N = 5
TOP_CORE = 3
TOP_REACCEL = 2

# reaccel 개선 파라미터(백테스트 튜닝 반영)
REACCEL_RJUMP_MIN = 2
REACCEL_DIST_MIN = 0.02
REACCEL_DIST_MAX = 0.12
REACCEL_RET3_MAX = 0.12
REACCEL_RET5_MAX = 0.18
REACCEL_ACCEL5_MIN = 0.0

BASE = Path(__file__).resolve().parent / "data"
BASE.mkdir(parents=True, exist_ok=True)
RAW_PATH = BASE / "daram_raw_1y.csv"
FINAL_PATH = BASE / "daram_raw_final.csv"
PRICE_PATH = BASE / "price_ohlcv.csv"

TODAY_PATH = BASE / "pension_candidates_top5_v11.csv"
WF_CAND_PATH = BASE / "walkforward_candidates.csv"
WF_SIM_PATH = BASE / "walkforward_simulation.csv"
WF_SUM_PATH = BASE / "walkforward_summary.csv"

# v10 파라미터
P = {
    "rank_max": 130, "ret1_max": 0.25, "ret3_max": 0.18,
    "ret5_min": 0.0, "ret5_max": 0.22,
    "dist_min": 0.0, "dist_max": 0.22, "dist_hard_max": 0.22,
    "pos_good_min": 0.02, "pos_good_max": 0.10,
    "mom_good_min": 0.03, "mom_good_max": 0.15,
    "w_accel": 0.3703352888750826, "w_net5": 0.14977215426861962,
    "w_rank": 0.04139011030112065, "w_shock": 0.005862953182818271,
    "w_pos": 0.1787681179887287, "w_mom": 0.25387137538362997,
    "net5_floor": 0.0,
}

RAW_COLS = ["일자","시장","구분","순위","종목명","티커","매수금액","매도금액","순매수금액","순매도금액"]

# =========================
# 유틸
# =========================
def safe_to_csv(df, path: Path):
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    except PermissionError:
        pass

    # 파일 잠금(엑셀 열림 등) 대비: 연속 대체 파일명으로 재시도
    for i in range(1, 31):
        alt = path.with_name(f"{path.stem}_new{i}{path.suffix}")
        try:
            df.to_csv(alt, index=False, encoding="utf-8-sig")
            print(f"[WARN] 파일 사용중, 대체 저장: {alt}", flush=True)
            return alt
        except PermissionError:
            continue

    # 최종 fallback: 타임스탬프 파일명
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    alt = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    df.to_csv(alt, index=False, encoding="utf-8-sig")
    print(f"[WARN] 파일 잠금 지속, 타임스탬프 저장: {alt}", flush=True)
    return alt
def fix_ticker(x):
    s = str(x).strip().replace(".0", "")
    s = "".join(ch for ch in s if ch.isdigit())
    return s.zfill(6)[-6:] if s else ""

def norm_name(s):
    s = "" if pd.isna(s) else str(s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\d{6}", "", s)
    s = re.sub(r"KOSPI|KOSDAQ", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def recent_business_day(d: date):
    x = d
    while x.weekday() >= 5:
        x -= timedelta(days=1)
    return x

def business_days(start_d: date, end_d: date):
    d = start_d
    while d <= end_d:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)

def safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.zeros_like(a, dtype=float)
    m = np.abs(b) > 1e-12
    out[m] = a[m] / b[m]
    return out

def date_pct_rank(s: pd.Series):
    return s.rank(pct=True, method="average")


def get_raw_collect_end_date(now_dt=None):
    now_dt = now_dt or datetime.now()
    today_bd = recent_business_day(now_dt.date())
    if now_dt.hour < 16:
        return recent_business_day(today_bd - timedelta(days=1)), "before_1600"
    return today_bd, "after_1600"

def check_day_buy_sell_coverage(raw_df, day_d):
    if raw_df is None or len(raw_df) == 0:
        return 0, 0
    x = raw_df.copy()
    if "일자" not in x.columns or "구분" not in x.columns:
        return 0, 0
    x["일자_d"] = pd.to_datetime(x["일자"], errors="coerce").dt.date
    d = x[x["일자_d"] == day_d]
    buy_cnt = int((d["구분"] == "순매수").sum())
    sell_cnt = int((d["구분"] == "순매도").sum())
    return buy_cnt, sell_cnt

# =========================
# RAW 증분수집 (항상 실행)
# =========================
def to_num(x):
    s = str(x).replace(",", "").replace("억원", "").replace("백만원", "").strip()
    s = re.sub(r"[^0-9\.\-]", "", s)
    if s == "":
        return 0.0
    try:
        return float(s)
    except:
        return 0.0

def click_tab(page, tab_name):
    sels = [
        f"button:has-text('{tab_name}')",
        f"a:has-text('{tab_name}')",
        f"[role='tab']:has-text('{tab_name}')",
        f"text={tab_name}",
    ]
    for sel in sels:
        try:
            page.locator(sel).first.click(timeout=2500, force=True)
            return True
        except:
            pass
    return False

def extract_visible_tables(page):
    return page.evaluate("""() => {
      const out = [];
      const tables = Array.from(document.querySelectorAll('table'));
      for (const tb of tables) {
        const thead = tb.querySelector('thead');
        const tbody = tb.querySelector('tbody');
        if (!thead || !tbody) continue;
        const st = window.getComputedStyle(tb);
        if (st.display === 'none' || st.visibility === 'hidden') continue;
        const headers = Array.from(thead.querySelectorAll('th')).map(x => (x.innerText||'').trim());
        if (!headers.some(h => h.includes('순위')) || !headers.some(h => h.includes('종목'))) continue;
        const rows = Array.from(tbody.querySelectorAll('tr')).map(tr =>
          Array.from(tr.querySelectorAll('td')).map(td => (td.innerText||'').trim())
        ).filter(r => r.length>0);
        if (rows.length>0) out.push({headers, rows});
      }
      return out;
    }""")

def idx_contains(headers, keys):
    for i, h in enumerate(headers):
        if any(k in str(h) for k in keys):
            return i
    return -1

def parse_side(page, dt_str, side):
    tables = extract_visible_tables(page)
    out = []
    for t in tables:
        headers, rows = t["headers"], t["rows"]
        i_rank = idx_contains(headers, ["순위"])
        i_name = idx_contains(headers, ["종목명","종목"])
        i_code = idx_contains(headers, ["종목코드","티커","code"])
        i_buy  = idx_contains(headers, ["매수금액"])
        i_sell = idx_contains(headers, ["매도금액"])
        if i_name < 0: 
            continue
        for r in rows:
            name = r[i_name] if i_name < len(r) else ""
            if not name:
                continue
            rank = r[i_rank] if i_rank >= 0 and i_rank < len(r) else ""
            code = r[i_code] if i_code >= 0 and i_code < len(r) else ""
            buy  = to_num(r[i_buy]) if i_buy >= 0 and i_buy < len(r) else 0.0
            sell = to_num(r[i_sell]) if i_sell >= 0 and i_sell < len(r) else 0.0
            if side == "순매수":
                net_buy, net_sell = max(0.0, buy - sell), 0.0
            else:
                net_buy, net_sell = 0.0, max(0.0, sell - buy)
            out.append({
                "일자": dt_str, "시장": "전체", "구분": side, "순위": to_num(rank),
                "종목명": name, "티커": fix_ticker(code),
                "매수금액": buy, "매도금액": sell, "순매수금액": net_buy, "순매도금액": net_sell
            })
    return pd.DataFrame(out)

def collect_dates(date_list):
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for d in date_list:
            dt_str = d.isoformat()
            url = f"https://www.daramtickers.com/?date={dt_str}"
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                if not click_tab(page, "전체"):
                    continue
                time.sleep(1)
                if click_tab(page, "순매수"):
                    time.sleep(1)
                    d1 = parse_side(page, dt_str, "순매수")
                    if not d1.empty: rows.append(d1)
                if click_tab(page, "전체"):
                    time.sleep(1)
                if click_tab(page, "순매도"):
                    time.sleep(1)
                    d2 = parse_side(page, dt_str, "순매도")
                    if not d2.empty: rows.append(d2)
            except Exception:
                pass
        browser.close()
    if rows:
        x = pd.concat(rows, ignore_index=True)
        for c in RAW_COLS:
            if c not in x.columns: x[c] = ""
        x = x[RAW_COLS]
        x["티커"] = x["티커"].apply(fix_ticker)
        x["순위"] = pd.to_numeric(x["순위"], errors="coerce").fillna(999999).astype(int)
        return x
    return pd.DataFrame(columns=RAW_COLS)

def update_raw_incremental_mandatory():
    BASE.mkdir(parents=True, exist_ok=True)
    collect_end, gate_state = get_raw_collect_end_date()
    latest_bd = collect_end
    print(f"[RAW GATE] {gate_state} | 수집종료일={collect_end}", flush=True)
    if RAW_PATH.exists():
        raw = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
        for c in RAW_COLS:
            if c not in raw.columns: raw[c] = ""
        raw["일자"] = pd.to_datetime(raw["일자"], errors="coerce").dt.date
        raw = raw.dropna(subset=["일자"]).copy()
        last_d = raw["일자"].max() if len(raw) else None
    else:
        raw = pd.DataFrame(columns=RAW_COLS)
        last_d = None

    if last_d is None:
        start_d = latest_bd - timedelta(days=365)
    else:
        start_d = last_d + timedelta(days=1)

    if start_d > latest_bd:
        print(f"[RAW] 추가 수집 대상 없음", flush=True)
        return raw

    targets = list(business_days(start_d, latest_bd))
    print(f"[RAW] 증분 수집: {targets[0]} ~ {targets[-1]} ({len(targets)}일)", flush=True)

    new_raw = collect_dates(targets)
    if not new_raw.empty:
        out = pd.concat([raw, new_raw], ignore_index=True)
    else:
        out = raw.copy()

    for c in RAW_COLS:
        if c not in out.columns: out[c] = ""
    out["티커"] = out["티커"].apply(fix_ticker)
    out = out.drop_duplicates(subset=["일자","구분","종목명"], keep="last")
    out = out[RAW_COLS]
    safe_to_csv(out, RAW_PATH)
    print(f"[RAW DONE] {RAW_PATH} rows={len(out)}", flush=True)

    if gate_state == "after_1600":
        bcnt, scnt = check_day_buy_sell_coverage(out, collect_end)
        print(f"[RAW CHECK] {collect_end} 순매수={bcnt} 순매도={scnt}", flush=True)
        if bcnt == 0 or scnt == 0:
            print("[WARN] 16시 이후인데 당일 RAW가 불완전할 수 있습니다(순매수/순매도 확인).", flush=True)

    return out

# =========================
# FINAL 생성 (항상 실행)
# =========================
def build_final_from_raw(raw_df):
    x = raw_df.copy()
    for c in RAW_COLS:
        if c not in x.columns:
            x[c] = ""
    x["종목명"] = x["종목명"].fillna("").astype(str)
    x["티커"] = x["티커"].apply(fix_ticker)
    name_code = x["종목명"].str.extract(r"(\d{6})", expand=False).fillna("")
    x.loc[x["티커"] == "", "티커"] = name_code[x["티커"] == ""]
    x["티커"] = x["티커"].apply(fix_ticker)
    mk = x["종목명"].str.upper()
    x["상장시장"] = "미확인"
    x.loc[mk.str.contains("KOSPI", na=False), "상장시장"] = "KOSPI"
    x.loc[mk.str.contains("KOSDAQ", na=False), "상장시장"] = "KOSDAQ"
    x["섹터"] = "미확인"
    x["섹터클러스터"] = "기타"
    x["종목명"] = x["종목명"].map(norm_name)
    cols = ["일자","시장","상장시장","구분","순위","종목명","티커","섹터","섹터클러스터","매수금액","매도금액","순매수금액","순매도금액"]
    for c in cols:
        if c not in x.columns: x[c] = ""
    x = x[cols]
    safe_to_csv(x, FINAL_PATH)
    print(f"[FINAL DONE] {FINAL_PATH} rows={len(x)}", flush=True)
    return x

# =========================
# PRICE 증분업데이트 (항상 실행)
# =========================
def normalize_price_df(p):
    cols = ["일자","티커","시가","고가","저가","종가","거래량"]
    if p is None or len(p) == 0:
        return pd.DataFrame(columns=cols)
    p = p.copy().rename(columns={
        "Date":"일자","date":"일자","Open":"시가","High":"고가","Low":"저가","Close":"종가","Volume":"거래량",
        "ticker":"티커","code":"티커","Code":"티커"
    })
    if "일자" not in p.columns:
        p = p.reset_index().rename(columns={"index":"일자"})
    if "일자" not in p.columns:
        return pd.DataFrame(columns=cols)
    if "티커" not in p.columns:
        p["티커"] = ""
    for c in ["시가","고가","저가","종가","거래량"]:
        if c not in p.columns:
            p[c] = np.nan
    p["일자"] = pd.to_datetime(p["일자"], errors="coerce")
    p = p[p["일자"].notna()].copy()
    if p.empty:
        return pd.DataFrame(columns=cols)
    p["일자"] = p["일자"].dt.date
    p["티커"] = p["티커"].apply(fix_ticker)
    for c in ["시가","고가","저가","종가","거래량"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    return p[cols].drop_duplicates(["티커","일자"], keep="last")

def update_price_cache_incremental(final_df):
    latest_bd = recent_business_day(date.today())
    print(f"[PRICE END] {latest_bd}", flush=True)
    tickers = sorted([t for t in final_df["티커"].apply(fix_ticker).unique().tolist() if re.match(r"^\d{6}$", t)])
    if PRICE_PATH.exists():
        old = normalize_price_df(pd.read_csv(PRICE_PATH, encoding="utf-8-sig"))
    else:
        old = pd.DataFrame(columns=["일자","티커","시가","고가","저가","종가","거래량"])

    add_rows = []
    cache_cnt, new_cnt = 0, 0
    for code in tickers:
        hist = old[old["티커"] == code]
        if len(hist):
            last_d = max(hist["일자"])
            st = last_d + timedelta(days=1)
            if st > latest_bd:
                cache_cnt += 1
                continue
        else:
            st = latest_bd - timedelta(days=500)
        try:
            h = fdr.DataReader(code, st.isoformat(), latest_bd.isoformat())
            if h is None or h.empty:
                continue
            h = h.rename(columns={"Open":"시가","High":"고가","Low":"저가","Close":"종가","Volume":"거래량"})
            h = h.reset_index().rename(columns={"Date":"일자","index":"일자"})
            h["티커"] = code
            h = normalize_price_df(h)
            if len(h):
                add_rows.append(h)
                new_cnt += 1
        except Exception:
            pass

    merged = pd.concat([old] + add_rows, ignore_index=True) if add_rows else old
    merged = normalize_price_df(merged)
    safe_to_csv(merged, PRICE_PATH)
    print(f"[PRICE] 기존 캐시 사용 종목 수: {cache_cnt}", flush=True)
    print(f"[PRICE] 신규 다운로드 종목 수: {new_cnt}", flush=True)
    print(f"[PRICE DONE] {PRICE_PATH} rows={len(merged)}", flush=True)

# =========================
# 모델
# =========================
def load_data():
    df = pd.read_csv(FINAL_PATH, encoding="utf-8-sig")
    df["일자"] = pd.to_datetime(df["일자"], errors="coerce")
    df = df.dropna(subset=["일자"]).copy()
    df["일자_d"] = df["일자"].dt.date
    df["티커"] = df["티커"].apply(fix_ticker)
    df["순매수금액"] = pd.to_numeric(df["순매수금액"], errors="coerce").fillna(0.0)
    df["순위"] = pd.to_numeric(df["순위"], errors="coerce")

    px = pd.read_csv(PRICE_PATH, encoding="utf-8-sig")
    px["일자"] = pd.to_datetime(px["일자"], errors="coerce")
    px = px.dropna(subset=["일자"]).copy()
    px["일자_d"] = px["일자"].dt.date
    px["티커"] = px["티커"].apply(fix_ticker)
    for src, dst in [("Open","시가"),("High","고가"),("Low","저가"),("Close","종가")]:
        if dst not in px.columns and src in px.columns:
            px[dst] = px[src]
    for c in ["시가","고가","저가","종가"]:
        px[c] = pd.to_numeric(px[c], errors="coerce")
    px = px.sort_values(["티커","일자"]).drop_duplicates(["티커","일자_d"], keep="last")
    return df, px

def build_panel(df, px):
    buy = df[df["구분"] == "순매수"].copy()
    buy = buy[(buy["티커"].str.match(r"^\d{6}$", na=False)) & (buy["종목명"].fillna("") != "")]
    flow = buy.groupby(["일자_d","티커"], as_index=False).agg(
        종목명=("종목명","last"), 상장시장=("상장시장","last"),
        net_today=("순매수금액","sum"), rank_latest=("순위","min")
    ).sort_values(["티커","일자_d"])

    g = flow.groupby("티커", group_keys=False)
    flow["net_3d"] = g["net_today"].transform(lambda x: x.rolling(3, min_periods=1).sum())
    flow["net_5d"] = g["net_today"].transform(lambda x: x.rolling(5, min_periods=1).sum())
    flow["net_20d"] = g["net_today"].transform(lambda x: x.rolling(20, min_periods=1).sum())
    flow["prev_5d"] = g["net_today"].transform(lambda x: x.shift(5).rolling(5, min_periods=1).sum())
    flow["accel_5"] = flow["net_5d"] - flow["prev_5d"].fillna(0.0)
    flow["rank_avg_10d"] = g["rank_latest"].transform(lambda x: x.rolling(10, min_periods=1).mean())
    flow["rank_jump_10d"] = flow["rank_avg_10d"] - flow["rank_latest"]
    flow["buy_shock"] = safe_div(flow["net_today"].values, (np.abs(flow["net_20d"].values) / 20.0))
    flow["rank_good"] = -pd.to_numeric(flow["rank_latest"], errors="coerce").fillna(999999)

    price = px.copy().sort_values(["티커","일자"])
    pg = price.groupby("티커", group_keys=False)
    price["ret_1d"] = pg["종가"].pct_change(1)
    price["ret_3d"] = pg["종가"].pct_change(3)
    price["ret_5d"] = pg["종가"].pct_change(5)
    price["ema20"] = pg["종가"].transform(lambda x: x.ewm(span=20, adjust=False).mean())
    price["ema60"] = pg["종가"].transform(lambda x: x.ewm(span=60, adjust=False).mean())
    price["dist_ema20"] = safe_div((price["종가"] - price["ema20"]).values, price["ema20"].values)
    prev_close = pg["종가"].shift(1)
    price["gap_up"] = safe_div((price["시가"] - prev_close).values, prev_close.values)
    body_top = np.maximum(price["시가"].values, price["종가"].values)
    upper = np.maximum(0.0, price["고가"].values - body_top)
    rng = np.maximum(1e-9, price["고가"].values - price["저가"].values)
    price["upper_wick_ratio"] = safe_div(upper, rng)
    hh20 = pg["고가"].transform(lambda x: x.rolling(20, min_periods=1).max())
    price["pullback_20d_pct"] = safe_div((hh20 - price["종가"]).values, price["종가"].values) * 100.0
    # 백테스트 타깃: t+1 시가 진입, t+6 종가 청산(5거래일 보유)
    price["entry_open_t1"] = pg["시가"].shift(-1)
    price["exit_close_t6"] = pg["종가"].shift(-6)
    price["target_ret_5d"] = safe_div((price["exit_close_t6"] - price["entry_open_t1"]).values, price["entry_open_t1"].values)

    hi_list = []
    for _, g2 in price.groupby("티커"):
        h = g2["고가"].values
        e = g2["시가"].shift(-1).values
        arr = np.full(len(g2), np.nan)
        for i in range(len(g2)):
            j, k = i + 1, i + 6
            if k < len(g2) and not np.isnan(e[i]) and e[i] > 0:
                arr[i] = (np.nanmax(h[j:k + 1]) - e[i]) / e[i]
        hi_list.append(pd.Series(arr, index=g2.index))
    price["target_max_high_5d"] = pd.concat(hi_list).sort_index() if hi_list else np.nan

    keep = price[["일자_d","티커","ret_1d","ret_3d","ret_5d","dist_ema20","pullback_20d_pct","gap_up","upper_wick_ratio","ema20","ema60","target_ret_5d","target_max_high_5d"]]
    return flow.merge(keep, on=["일자_d","티커"], how="inner").sort_values(["일자_d","티커"])

def score_day(day_df):
    x = day_df.copy()
    filt = (
        (x["rank_latest"] <= P["rank_max"]) &
        (x["net_today"] > 0) &
        (x["net_5d"] >= P["net5_floor"]) &
        (x["accel_5"] > 0) &
        (x["ret_1d"] < P["ret1_max"]) &
        (x["ret_3d"] > -0.12) & (x["ret_3d"] <= P["ret3_max"]) &
        (x["ret_5d"] >= P["ret5_min"]) & (x["ret_5d"] <= P["ret5_max"]) &
        (x["dist_ema20"] >= P["dist_min"]) & (x["dist_ema20"] <= P["dist_max"]) &
        (x["dist_ema20"] < P["dist_hard_max"]) &
        (x["ema20"] > x["ema60"])
    )
    x = x[filt].copy()
    if x.empty:
        return x

    x["p_accel5"] = date_pct_rank(x["accel_5"])
    x["p_net5"] = date_pct_rank(x["net_5d"])
    x["p_rank_good"] = date_pct_rank(x["rank_good"])
    x["p_shock"] = date_pct_rank(x["buy_shock"])
    x["p_ret5"] = date_pct_rank(x["ret_5d"])
    x["price_flow_gap"] = x["p_ret5"] - x["p_shock"]

    # v11_research 당시 사용한 최소 anti-fake
    anti_fake = (
        ~((x["upper_wick_ratio"] >= 0.48) & (x["ret_3d"] > 0.07)) &
        ~((x["gap_up"] >= 0.05) & (x["ret_1d"] <= 0.0))
    )
    x = x[anti_fake].copy()
    if x.empty:
        return x

    # 가격 위치/모멘텀 스위트 스팟
    x["p_pos"] = 1.0 - np.minimum(1.0, (x["dist_ema20"] - 0.06).abs() / 0.10)
    x["p_mom"] = 1.0 - np.minimum(1.0, (x["ret_5d"] - 0.09).abs() / 0.15)

    x["selection_score"] = (
        P["w_accel"] * x["p_accel5"] +
        P["w_net5"] * x["p_net5"] +
        P["w_rank"] * x["p_rank_good"] +
        P["w_shock"] * x["p_shock"] +
        P["w_pos"] * x["p_pos"] +
        P["w_mom"] * x["p_mom"]
    )

    out = x.sort_values(["selection_score","net_today","accel_5","티커"], ascending=[False,False,False,True], kind="mergesort").head(TOP_N).copy()
    out["track"] = "v11"
    out["model_type"] = "v11_research"
    return out
def run_today(panel):
    bd = panel["일자_d"].max()
    print(f"[MODEL DATE] 기준일: {bd}", flush=True)
    day = panel[panel["일자_d"] == bd].copy()
    top = score_day(day)
    out_cols = ["기준일","track","rank_in_model","종목명","티커","model_type","selection_score","net_today","net_5d","accel_5","ret_3d","ret_5d","dist_ema20","pullback_20d_pct","gap_up","upper_wick_ratio","price_flow_gap"]
    if top.empty:
        safe_to_csv(pd.DataFrame(columns=out_cols), TODAY_PATH)
        print("[DONE] today 후보 0개", flush=True)
        return
    top = top.reset_index(drop=True)
    top["기준일"] = str(bd)
    top["rank_in_model"] = top.index + 1
    safe_to_csv(top[out_cols], TODAY_PATH)
    print(f"[DONE] {TODAY_PATH}", flush=True)
    print(top[out_cols].to_string(index=False), flush=True)

def run_walkforward(panel):
    sdt = pd.to_datetime(START_DATE).date()
    edt = recent_business_day(date.today())
    print(f"[WF RANGE] {sdt} ~ {edt}", flush=True)
    rows = []
    for d in sorted(panel["일자_d"].unique()):
        if sdt <= d <= edt:
            top = score_day(panel[panel["일자_d"] == d].copy())
            if not top.empty:
                top = top.reset_index(drop=True)
                top["기준일"] = str(d)
                top["rank_in_model"] = top.index + 1
                rows.append(top)
    cand = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    safe_to_csv(cand, WF_CAND_PATH)
    if not cand.empty:
        sim = cand.copy()
        sim["ret_close_5d"] = pd.to_numeric(sim.get("target_ret_5d", np.nan), errors="coerce")
        sim["max_high_ret_5d"] = pd.to_numeric(sim.get("target_max_high_5d", np.nan), errors="coerce")
        sim_cols = ["기준일","track","rank_in_model","종목명","티커","model_type","selection_score","ret_close_5d","max_high_ret_5d"]
        for c in sim_cols:
            if c not in sim.columns:
                sim[c] = np.nan
        sim = sim[sim_cols]
    else:
        sim = pd.DataFrame(columns=["기준일","track","rank_in_model","종목명","티커","model_type","selection_score","ret_close_5d","max_high_ret_5d"])
    safe_to_csv(sim, WF_SIM_PATH)

    if not sim.empty:
        agg = []
        for bd, g in sim.groupby("기준일"):
            x = pd.to_numeric(g["ret_close_5d"], errors="coerce")
            h = pd.to_numeric(g["max_high_ret_5d"], errors="coerce")
            agg.append({
                "기준일": bd,
                "avg_ret_close_5d": float(x.mean()) if len(x.dropna()) else np.nan,
                "win_rate_close_5d": float((x > 0).mean()) if len(x.dropna()) else np.nan,
                "hit_rate_high_5pct_5d": float((h >= 0.05).mean()) if len(h.dropna()) else np.nan,
                "hit_rate_high_7pct_5d": float((h >= 0.07).mean()) if len(h.dropna()) else np.nan,
                "loss_rate_3pct_5d": float((x <= -0.03).mean()) if len(x.dropna()) else np.nan,
            })
        summary = pd.DataFrame(agg).sort_values("기준일")
    else:
        summary = pd.DataFrame(columns=["기준일","avg_ret_close_5d","win_rate_close_5d","hit_rate_high_5pct_5d","hit_rate_high_7pct_5d","loss_rate_3pct_5d"])
    safe_to_csv(summary, WF_SUM_PATH)
    print(f"[DONE] {WF_CAND_PATH}", flush=True)

def main():
    print(f"[MODE] {MODE}", flush=True)
    print(f"[STEP 1] RAW 증분 업데이트 시작", flush=True)
    raw = update_raw_incremental_mandatory()
    print(f"[DATA DATE] RAW 최신일: {pd.to_datetime(raw['일자'], errors='coerce').max()}", flush=True)

    print(f"[STEP 2] FINAL 생성", flush=True)
    final = build_final_from_raw(raw)
    print(f"[DATA DATE] FINAL 최신일: {pd.to_datetime(final['일자'], errors='coerce').max()}", flush=True)

    print(f"[STEP 3] PRICE 증분 업데이트", flush=True)
    update_price_cache_incremental(final)
    px = pd.read_csv(PRICE_PATH, encoding="utf-8-sig")
    px["일자"] = pd.to_datetime(px["일자"], errors="coerce")
    print(f"[DATA DATE] PRICE 최신일: {px['일자'].max()}", flush=True)

    print(f"[STEP 4] 모델 실행", flush=True)
    df, px2 = load_data()
    panel = build_panel(df, px2)
    if MODE == "today":
        run_today(panel)
    elif MODE == "walkforward":
        run_walkforward(panel)
        # walkforward 실행 후에도 today 후보를 항상 갱신
        run_today(panel)
    else:
        raise ValueError("MODE는 today/walkforward만 지원")
    print("[DONE] 전체 완료", flush=True)

if __name__ == "__main__":
    main()









