import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
TWSE_HOST = "https://" + "openapi." + "twse.com.tw"
TWSE_INFO_URL = f"{TWSE_HOST}/v1/opendata/t187ap03_L"
TWSE_PRICE_URL = f"{TWSE_HOST}/v1/exchangeReport/STOCK_DAY_ALL"

INDUSTRY_MAP = {
    "01": "水泥工業", "02": "食品工業", "03": "塑膠工業", "04": "紡織纖維",
    "05": "電機機械", "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙工業",
    "10": "鋼鐵工業", "11": "橡膠工業", "12": "汽車工業", "13": "電子工業",
    "14": "建材營造業", "15": "航運業", "16": "觀光餐旅", "17": "金融保險業",
    "18": "貿易百貨業", "19": "綜合", "20": "其他業", "21": "化學工業",
    "22": "生技醫療業", "23": "油電燃氣業", "24": "半導體業",
    "25": "電腦及週邊設備業", "26": "光電業", "27": "通信網路業",
    "28": "電子零組件業", "29": "電子通路業", "30": "資訊服務業",
    "31": "其他電子業", "32": "文化創意業", "33": "農業科技業",
    "34": "電子商務", "35": "綠能環保", "36": "數位雲端",
    "37": "運動休閒", "38": "居家生活", "91": "存託憑證",
}

REQUIRED_INFO = {"公司代號", "公司簡稱", "產業別", "實收資本額"}
REQUIRED_PRICE = {"Code", "ClosingPrice"}


def taipei_today():
    return datetime.now(ZoneInfo("Asia/Taipei")).date()


def fetch_json_dataframe(url, required_columns, label):
    response = requests.get(url, headers=HEADERS, timeout=25)
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"{label} API 回傳不是有效 JSON") from exc

    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{label} API 回傳空資料或格式不是清單")

    frame = pd.DataFrame(payload)
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"{label} API 缺少必要欄位：{', '.join(sorted(missing))}")
    return frame


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def get_candidate_universe(max_per_industry: int = 12, max_total: int = 200) -> pd.DataFrame:
    """建立上市候選股票池（以估算市值篩選，降低 yfinance 抓價負擔）。"""
    info_df = fetch_json_dataframe(TWSE_INFO_URL, REQUIRED_INFO, "上市公司基本資料")
    price_df = fetch_json_dataframe(TWSE_PRICE_URL, REQUIRED_PRICE, "上市每日行情")

    info_df = info_df[list(REQUIRED_INFO)].copy()
    price_df = price_df[list(REQUIRED_PRICE)].copy()

    info_df["公司代號"] = info_df["公司代號"].astype(str).str.strip()
    price_df["Code"] = price_df["Code"].astype(str).str.strip()

    info_df["產業別"] = (
        info_df["產業別"]
        .replace(r"^\s*$", pd.NA, regex=True)
        .astype("string")
        .str.strip()
        .replace(INDUSTRY_MAP)
    )
    info_df["實收資本額"] = pd.to_numeric(info_df["實收資本額"], errors="coerce")
    price_df["ClosingPrice"] = pd.to_numeric(
        price_df["ClosingPrice"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )

    merged = info_df.merge(
        price_df, left_on="公司代號", right_on="Code", how="inner", validate="one_to_one"
    )
    excluded = ["存託憑證", "其他", "其他業", "綜合"]
    merged = merged[~merged["產業別"].isin(excluded)].dropna(
        subset=["公司代號", "公司簡稱", "產業別", "實收資本額", "ClosingPrice"]
    )
    merged = merged[(merged["實收資本額"] > 0) & (merged["ClosingPrice"] > 0)].copy()
    if merged.empty:
        raise ValueError("上市公司資料與行情合併後沒有可用資料")

    merged["估算市值"] = (merged["實收資本額"] / 10.0) * merged["ClosingPrice"]

    per_ind = (
        merged.sort_values("估算市值", ascending=False)
        .groupby("產業別", sort=False)
        .head(max_per_industry)
    )
    per_ind = per_ind.sort_values("估算市值", ascending=False).head(max_total).reset_index(drop=True)
    per_ind["估算市值(億元)"] = per_ind["估算市值"] / 100_000_000
    return per_ind[["公司代號", "公司簡稱", "產業別", "估算市值", "估算市值(億元)"]]


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def get_top10_industries_top3_stocks():
    """保留相容介面：靜態市值前 10 大產業 × 各產業前 3 檔。"""
    universe = get_candidate_universe(max_per_industry=10, max_total=300)
    industry_rank = (
        universe.groupby("產業別", dropna=True)["估算市值"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    top10_industries = industry_rank.index.tolist()
    industry_order = {ind: idx for idx, ind in enumerate(top10_industries)}
    top3 = (
        universe[universe["產業別"].isin(top10_industries)]
        .assign(_order=lambda d: d["產業別"].map(industry_order))
        .sort_values(["_order", "估算市值"], ascending=[True, False])
        .groupby("產業別", sort=False)
        .head(3)
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    return top3[["公司代號", "公司簡稱", "產業別", "估算市值(億元)"]], top10_industries


def get_rolling_top5_industries_top5_stocks(
    universe_df: pd.DataFrame,
    batch_closes: dict,
    lookback_days: int = 126,
    weighting: str = "equal",
    min_industry_stocks: int = 3,
    top_industries: int = 5,
    top_stocks_per_industry: int = 5,
):
    """依滾動動能與最低樣本數門檻選前 N 大產業，再於各產業選前 M 大公司。"""
    mom_col = f"動能報酬({lookback_days}D%)"
    rows = []

    for _, r in universe_df.iterrows():
        code = str(r["公司代號"]).strip()
        frame = _to_ohlc_frame(batch_closes.get(f"{code}.TW"))
        if frame.empty or len(frame) <= lookback_days:
            continue
        close_s = frame["Close"]
        base_price = float(close_s.iloc[-1 - lookback_days])
        last_price = float(close_s.iloc[-1])
        if base_price <= 0:
            continue
        mom_ret = (last_price / base_price - 1.0) * 100.0
        rows.append(
            {
                "公司代號": code,
                "公司簡稱": r["公司簡稱"],
                "產業別": r["產業別"],
                "估算市值": float(r["估算市值"]),
                "估算市值(億元)": round(float(r["估算市值(億元)"]), 1),
                mom_col: round(mom_ret, 2),
            }
        )

    mom_df = pd.DataFrame(rows)
    if mom_df.empty:
        return pd.DataFrame(), [], pd.DataFrame()

    ind_rows = []
    for ind, grp in mom_df.groupby("產業別"):
        sample_n = len(grp)
        if sample_n < int(min_industry_stocks):
            continue
        if weighting == "mcap" and grp["估算市值"].sum() > 0:
            weights = grp["估算市值"] / grp["估算市值"].sum()
            ind_mom = float((grp[mom_col] * weights).sum())
        else:
            ind_mom = float(grp[mom_col].mean())
        ind_rows.append(
            {
                "產業別": ind,
                "有效樣本數": sample_n,
                "產業動能(%)": round(ind_mom, 2),
            }
        )

    if not ind_rows:
        return pd.DataFrame(), [], pd.DataFrame()

    ind_df = pd.DataFrame(ind_rows).sort_values("產業動能(%)", ascending=False).reset_index(drop=True)
    top_ind_list = ind_df.head(top_industries)["產業別"].tolist()
    ind_order = {ind: idx for idx, ind in enumerate(top_ind_list)}

    selected = (
        mom_df[mom_df["產業別"].isin(top_ind_list)]
        .assign(_order=lambda d: d["產業別"].map(ind_order))
        .sort_values(["_order", mom_col], ascending=[True, False])
        .groupby("產業別", sort=False)
        .head(top_stocks_per_industry)
        .drop(columns=["_order", "估算市值"])
        .reset_index(drop=True)
    )
    return selected, top_ind_list, ind_df


@st.cache_data(ttl=60 * 60, show_spinner=False)
def download_batch_closes(tickers):
    """Download adjusted daily OHLC data. Kept name for app compatibility."""
    unique_tickers = sorted({str(t).strip() for t in tickers if str(t).strip()})
    if not unique_tickers:
        return {}

    downloaded = yf.download(
        unique_tickers, period="3y", interval="1d", auto_adjust=True,
        progress=False, threads=False, group_by="column",
    )
    if downloaded is None or downloaded.empty:
        return {}

    result = {}
    required = ["Open", "High", "Low", "Close"]
    if isinstance(downloaded.columns, pd.MultiIndex):
        level0 = downloaded.columns.get_level_values(0)
        level1 = downloaded.columns.get_level_values(1)
        if set(required).issubset(set(level0)):
            for ticker in unique_tickers:
                if ticker in level1:
                    frame = downloaded.loc[:, pd.IndexSlice[required, ticker]].copy()
                    frame.columns = frame.columns.get_level_values(0)
                    frame = frame[required].apply(pd.to_numeric, errors="coerce").dropna(subset=["High", "Low", "Close"])
                    result[ticker] = frame[~frame.index.duplicated(keep="last")].sort_index()
        elif set(required).issubset(set(level1)):
            for ticker in unique_tickers:
                if ticker in level0:
                    frame = downloaded.loc[ticker, required].copy()
                    frame.columns = required
                    frame = frame.apply(pd.to_numeric, errors="coerce").dropna(subset=["High", "Low", "Close"])
                    result[ticker] = frame[~frame.index.duplicated(keep="last")].sort_index()
    elif set(required).issubset(set(downloaded.columns)) and len(unique_tickers) == 1:
        frame = downloaded[required].copy().apply(pd.to_numeric, errors="coerce").dropna(subset=["High", "Low", "Close"])
        result[unique_tickers[0]] = frame[~frame.index.duplicated(keep="last")].sort_index()
    return result


def _to_ohlc_frame(data):
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.Series):
        close = pd.to_numeric(data, errors="coerce")
        return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}).dropna()
    if not isinstance(data, pd.DataFrame) or data.empty:
        return pd.DataFrame()
    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if "Close" not in frame.columns:
        return pd.DataFrame()
    for col in ["Open", "High", "Low"]:
        if col not in frame.columns:
            frame[col] = frame["Close"]
    frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["High", "Low", "Close"])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def analyze_close_series(
    ticker, close, max_bias_pct=10.0, tp_mode="fixed", fixed_tp_pct=15.0,
    dynamic_r_mult=2.0, cooldown_trading_days=3,
):
    """Analyze trend, ATR-based exits, and re-entry cooldown from full history."""
    try:
        calc = _to_ohlc_frame(close)
        if len(calc) < 220:
            raise ValueError(f"有效 OHLC 資料不足 220 筆（目前 {len(calc)} 筆）")

        calc["MA20"] = calc["Close"].rolling(20, min_periods=20).mean()
        calc["MA50"] = calc["Close"].rolling(50, min_periods=50).mean()
        calc["MA200"] = calc["Close"].rolling(200, min_periods=200).mean()
        prev_close = calc["Close"].shift(1)
        tr = pd.concat([
            calc["High"] - calc["Low"],
            (calc["High"] - prev_close).abs(),
            (calc["Low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        calc["ATR14"] = tr.rolling(14, min_periods=14).mean()
        calc = calc.dropna(subset=["MA20", "MA50", "MA200", "ATR14"])
        if len(calc) < 5:
            raise ValueError("均線及 ATR 計算後有效資料不足")

        calc["entry_condition"] = (
            (calc["Close"] > calc["MA50"])
            & (calc["Close"] > calc["MA200"])
            & (calc["MA50"] > calc["MA200"])
            & (calc["MA20"] > calc["MA20"].shift(1))
        )
        calc["below_ma50"] = calc["Close"] < calc["MA50"]
        calc["below_ma200"] = calc["Close"] < calc["MA200"]
        calc["atr_break"] = calc["Close"] < (calc["MA50"] - calc["ATR14"])
        calc["ma50_two_day"] = calc["below_ma50"] & calc["below_ma50"].shift(1, fill_value=False)

        calc["exit_ma200_event"] = calc["below_ma200"] & ~calc["below_ma200"].shift(1, fill_value=False)
        calc["exit_atr_event"] = calc["atr_break"] & ~calc["atr_break"].shift(1, fill_value=False)
        calc["exit_ma50_event"] = calc["ma50_two_day"] & ~calc["ma50_two_day"].shift(1, fill_value=False)
        calc["exit_event"] = calc[["exit_ma200_event", "exit_atr_event", "exit_ma50_event"]].any(axis=1)

        today = calc.iloc[-1]
        yesterday = calc.iloc[-2]
        close_val = float(today["Close"])
        ma20_val, ma50_val, ma200_val = float(today["MA20"]), float(today["MA50"]), float(today["MA200"])
        atr_val = float(today["ATR14"])
        prev_ma20 = float(yesterday["MA20"])
        latest_date = pd.Timestamp(calc.index[-1]).date()
        data_age_days = (taipei_today() - latest_date).days
        data_is_stale = data_age_days > 4

        exit_events = calc.index[calc["exit_event"]]
        last_exit_date = pd.Timestamp(exit_events[-1]).date() if len(exit_events) else None
        trading_days_since_exit = None
        cooldown_remaining = 0
        if len(exit_events):
            last_exit_pos = calc.index.get_loc(exit_events[-1])
            trading_days_since_exit = int(len(calc) - 1 - last_exit_pos)
            cooldown_remaining = max(int(cooldown_trading_days) - trading_days_since_exit, 0)

        exit_ma200 = bool(today["exit_ma200_event"])
        exit_atr = bool(today["exit_atr_event"])
        exit_ma50 = bool(today["exit_ma50_event"])
        exit_confirmed = exit_ma200 or exit_atr or exit_ma50
        exit_warning = bool(today["below_ma50"])
        entry_today = bool(today["entry_condition"])
        bias_ma50_pct = (close_val - ma50_val) / ma50_val * 100.0
        is_overextended = bias_ma50_pct > max_bias_pct
        reentry_blocked = cooldown_remaining > 0
        actionable = entry_today and not is_overextended and not data_is_stale and not reentry_blocked and not exit_confirmed

        if exit_ma200:
            exit_reason = "收盤跌破 MA200（趨勢失效）"
        elif exit_atr:
            exit_reason = "單日收盤低於 MA50－1ATR14（加速離場）"
        elif exit_ma50:
            exit_reason = "連續兩個交易日收盤跌破 MA50"
        else:
            exit_reason = "—"

        if data_is_stale:
            status = "⚪ 資料可能過期"
        elif exit_confirmed:
            status = "🚨 今日觸發離場"
        elif reentry_blocked:
            status = f"⏳ 離場冷卻中（剩 {cooldown_remaining} 個交易日）"
        elif entry_today and is_overextended:
            status = "⚠️ 乖離過大（勿追高）"
        elif actionable and last_exit_date is not None:
            status = "🔁 冷卻結束且重新符合進場條件"
        elif actionable:
            status = "🟢 符合進場條件"
        elif exit_warning:
            status = "🟠 單日跌破 MA50 警戒"
        elif entry_today:
            status = "🔵 多頭條件成立（暫不可進場）"
        else:
            status = "🟡 區間觀察"

        target_gain_pct = fixed_tp_pct if tp_mode == "fixed" else max((close_val - ma50_val) / close_val * 100.0, 2.0) * dynamic_r_mult
        half_tp_price = close_val * (1.0 + target_gain_pct / 100.0)
        return {
            "日期": latest_date.strftime("%Y-%m-%d"),
            "資料距今天數": data_age_days, "資料過期": data_is_stale,
            "狀態總覽": status, "還原收盤": round(close_val, 2),
            "距離 MA50 (%)": round(bias_ma50_pct, 2),
            "ATR14": round(atr_val, 2), "MA50-1ATR": round(ma50_val - atr_val, 2),
            "初始風險 1R (%)": round(max((close_val - ma50_val) / close_val * 100.0, 2.0), 2),
            "出一半目標價": round(half_tp_price, 2), "出一半漲幅 (%)": round(target_gain_pct, 1),
            "MA20": round(ma20_val, 2), "MA50": round(ma50_val, 2), "MA200": round(ma200_val, 2),
            "MA20趨勢": "上升 📈" if ma20_val > prev_ma20 else "下彎/持平 📉",
            "離場訊號": exit_reason,
            "最近離場日期": last_exit_date.strftime("%Y-%m-%d") if last_exit_date else "—",
            "離場後交易日": trading_days_since_exit if trading_days_since_exit is not None else "—",
            "冷卻剩餘交易日": cooldown_remaining,
            "重新進場條件成立": bool(actionable and last_exit_date is not None),
            "_is_entry": entry_today,
            "_is_actionable": bool(actionable),
            "_is_overextended": bool(is_overextended),
            "_is_exit_warning": exit_warning,
            "_is_exit_confirmed": bool(exit_confirmed),
            "_exit_reason": exit_reason,
            "_last_exit_date": last_exit_date.strftime("%Y-%m-%d") if last_exit_date else "",
            "_cooldown_remaining": cooldown_remaining,
        }
    except Exception as exc:
        logger.exception("股票 %s 分析失敗：%s", ticker, exc)
        return {"_error": f"{ticker}: {exc}"}


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def get_stock_name_map():
    """取得全體 TWSE 上市公司 {代號: 公司簡稱} 對照字典。"""
    try:
        info_df = fetch_json_dataframe(TWSE_INFO_URL, REQUIRED_INFO, "上市公司基本資料")
        codes = info_df["公司代號"].astype(str).str.strip()
        names = info_df["公司簡稱"].astype(str).str.strip()
        return dict(zip(codes, names))
    except Exception as exc:
        logger.exception("取得股票名稱對照表失敗：%s", exc)
        return {}
