import logging
import math
import pandas as pd
import streamlit as st

from strategy_core import (
    analyze_close_series,
    download_batch_closes,
    get_candidate_universe,
    get_rolling_top5_industries_top5_stocks,
    get_stock_name_map,
    taipei_today,
)

st.set_page_config(page_title="台股多策略自動追蹤儀表板 v3.4", layout="wide")

logging.basicConfig(
    filename="app_errors.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

st.markdown(
    "<style>[data-testid='stMetricValue'] { font-size: 1.6rem !important; }</style>",
    unsafe_allow_html=True,
)

st.title("📈 台股多策略自動追蹤儀表板")
st.caption("v3.4｜滾動產業動能（前 5 大產業 × 前 5 檔、每週一換股、最低樣本數門檻）")

if "holdings_df" not in st.session_state:
    st.session_state["holdings_df"] = pd.DataFrame(
        [
            {
                "代號": "2330",
                "名稱": "台積電(範例)",
                "進場價": 1000.0,
                "已賣出一半": False,
                "持倉狀態": "持有中",
                "離場日期": "",
                "離場原因": "",
                "冷卻剩餘交易日": 0,
            }
        ]
    )
else:
    for _col, _default in {"持倉狀態": "持有中", "離場日期": "", "離場原因": "", "冷卻剩餘交易日": 0}.items():
        if _col not in st.session_state["holdings_df"].columns:
            st.session_state["holdings_df"][_col] = _default

if "rebalance_state" not in st.session_state:
    st.session_state["rebalance_state"] = {
        "anchor_week": None,
        "last_rebalance_date": None,
        "selected_df": pd.DataFrame(),
        "top_industries": [],
        "ind_rank_df": pd.DataFrame(),
    }

with st.sidebar:
    st.header("🎯 策略實戰模式")
    preset_mode = st.radio(
        "選擇執行模式",
        options=[
            "1. 主力推薦：純抱波段（有大盤濾網）",
            "2. 穩健分批：+15%出一半（有大盤濾網）",
            "3. 積極進取：純抱波段（關閉大盤濾網）",
            "4. 自訂模式：手動微調濾網與停利",
        ],
        index=0,
    )

    st.divider()
    st.subheader("🧭 滾動產業動能與換股設定")
    lookback_days = st.slider("滾動動能回看交易日", 40, 252, 126, 21)
    weighting_label = st.radio("產業動能加權方式", ["等權 (equal)", "市值加權 (mcap)"], index=0)
    weighting = "mcap" if "mcap" in weighting_label else "equal"
    min_industry_stocks = st.slider("最低樣本數門檻（家數）", 2, 10, 3, 1)
    max_per_industry = st.slider("候選池每產業上限", 6, 20, 12, 1)
    weekly_monday_only = st.checkbox("僅在每週一換股（鎖定名單）", value=True)
    force_rebalance = st.button("⚡ 手動立即重算名單（覆蓋鎖定）")

    st.divider()
    st.subheader("💰 半凱利部位試算器（保守基準）")
    total_capital = st.number_input(
        "總操作資金（新台幣元）",
        min_value=10000,
        max_value=1000000000,
        value=1000000,
        step=50000,
    )
    est_win_rate = st.slider("保守估計勝率 (%)", 20.0, 50.0, 33.0, 0.5)
    est_payoff = st.slider("保守估計盈虧比", 1.5, 8.0, 4.5, 0.1)

    p_win = est_win_rate / 100.0
    q_loss = 1.0 - p_win
    full_kelly_pct = max((est_payoff * p_win - q_loss) / est_payoff, 0.0) * 100.0
    half_kelly_pct = full_kelly_pct * 0.5
    per_slot_budget = total_capital * (half_kelly_pct / 100.0)

    st.metric("半凱利單檔建議上限", f"{half_kelly_pct:.2f}%", f"單檔約 {per_slot_budget:,.0f} 元", delta_color="off")

    st.divider()
    st.subheader("🛡️ 防追高乖離率濾網")
    max_bias_pct = st.slider("最大允許距離 MA50 (%)", 3.0, 25.0, 10.0, 0.5)

    if preset_mode.startswith("1."):
        market_filter_enabled = True
        tp_mode, fixed_tp_pct, dynamic_r_mult = "none", 9999.0, 2.0
    elif preset_mode.startswith("2."):
        market_filter_enabled = True
        tp_mode, fixed_tp_pct, dynamic_r_mult = "fixed", 15.0, 2.0
    elif preset_mode.startswith("3."):
        market_filter_enabled = False
        tp_mode, fixed_tp_pct, dynamic_r_mult = "none", 9999.0, 2.0
    else:
        market_filter_enabled = st.checkbox("啟用 0050 大盤進場濾網", value=True)
        tp_choice = st.radio("出場方式", ["純抱波段（抱到破線）", "固定漲幅出一半", "動態 R 倍數出一半"])
        if tp_choice == "純抱波段（抱到破線）":
            tp_mode, fixed_tp_pct, dynamic_r_mult = "none", 9999.0, 2.0
        elif tp_choice == "固定漲幅出一半":
            tp_mode, fixed_tp_pct, dynamic_r_mult = "fixed", st.slider("獲利達幾 % 先出一半", 8.0, 40.0, 15.0, 1.0), 2.0
        else:
            tp_mode, fixed_tp_pct, dynamic_r_mult = "dynamic", 15.0, st.slider("獲利達幾倍風險 (R)", 1.5, 4.0, 2.0, 0.5)

tab1, tab2, tab3 = st.tabs(
    [
        "📊 策略一：滾動前 5 大產業 × 前 5 檔",
        "💼 我的持倉監控（執行面板）",
        "➕ 策略二：新策略預留分頁",
    ]
)

today_tp = taipei_today()
iso_year, iso_week, iso_weekday = today_tp.isocalendar()
current_week_key = f"{iso_year}-W{iso_week:02d}"
is_monday = iso_weekday == 1

universe_df, scan_error, batch_closes = pd.DataFrame(), None, {}
try:
    with st.spinner("正在載入候選股票池與批次歷史行情..."):
        universe_df = get_candidate_universe(max_per_industry=max_per_industry, max_total=220)
        h_codes = st.session_state["holdings_df"]["代號"].dropna().astype(str).str.strip().tolist()
        all_tickers = ["0050.TW"] + [f"{c}.TW" for c in universe_df["公司代號"]] + [f"{c}.TW" for c in h_codes if c]
        batch_closes = download_batch_closes(all_tickers)
except Exception as exc:
    logger.exception("批次掃描失敗：%s", exc)
    scan_error = str(exc)

rb_state = st.session_state["rebalance_state"]
should_rebalance = False
rebalance_note = ""

if not scan_error and not universe_df.empty:
    if force_rebalance:
        should_rebalance = True
        rebalance_note = f"已於 {today_tp} 手動強制重算並鎖定本週名單。"
    elif not weekly_monday_only:
        should_rebalance = True
        rebalance_note = "已關閉週一鎖定，即時依最新滾動動能排序。"
    elif rb_state["selected_df"].empty:
        should_rebalance = True
        rebalance_note = f"首次啟動建立初始快照（{today_tp}）；後續將於每週一自動換股。"
    elif is_monday and rb_state["anchor_week"] != current_week_key:
        should_rebalance = True
        rebalance_note = f"今日為週一（{current_week_key}），已執行每週一自動換股。"
    else:
        rebalance_note = (
            f"非換股日（今日 {today_tp}），沿用 {rb_state['last_rebalance_date']} "
            f"鎖定名單（{rb_state['anchor_week']}）。"
        )

    if should_rebalance:
        selected_df, top5_industries, ind_rank_df = get_rolling_top5_industries_top5_stocks(
            universe_df=universe_df,
            batch_closes=batch_closes,
            lookback_days=lookback_days,
            weighting=weighting,
            min_industry_stocks=min_industry_stocks,
            top_industries=5,
            top_stocks_per_industry=5,
        )
        rb_state["anchor_week"] = current_week_key
        rb_state["last_rebalance_date"] = today_tp.strftime("%Y-%m-%d")
        rb_state["selected_df"] = selected_df
        rb_state["top_industries"] = top5_industries
        rb_state["ind_rank_df"] = ind_rank_df
        st.session_state["rebalance_state"] = rb_state

selected_list = rb_state["selected_df"]
top5_industries = rb_state["top_industries"]
ind_rank_df = rb_state["ind_rank_df"]
core_tp_mode = "fixed" if tp_mode == "none" else tp_mode

with tab1:
    st.caption(
        f"進場：收盤 > MA50 > MA200、MA20 上升且乖離 ≤ {max_bias_pct}% ｜ "
        f"換股規則：最低樣本數 ≥ {min_industry_stocks} 檔、前 5 大產業 × 各前 5 檔"
    )
    if rebalance_note:
        st.info(f"🗓️ {rebalance_note}")

    if st.button("🔄 清除快取並重新掃描最新數據", key="refresh_s1"):
        st.cache_data.clear()
        st.rerun()

    st.subheader("1️⃣ 大盤多空濾網：元大台灣 50（0050）")
    mkt = analyze_close_series("0050.TW", batch_closes.get("0050.TW"), max_bias_pct, core_tp_mode, fixed_tp_pct, dynamic_r_mult)
    market_allow_entry, market_status = False, "無法判斷"

    if mkt and "_error" not in mkt:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("最新行情日期", mkt["日期"])
        c2.metric("0050 還原收盤", f'{mkt["還原收盤"]:.2f}')
        c3.metric("距離 MA50", f'{mkt["距離 MA50 (%)"]:+.2f}%')
        c4.metric("MA20", f'{mkt["MA20"]:.2f}', mkt["MA20趨勢"], delta_color="off")
        c5.metric("MA50", f'{mkt["MA50"]:.2f}')
        c6.metric("MA200", f'{mkt["MA200"]:.2f}')

        market_allow_entry = mkt["還原收盤"] > mkt["MA50"] > mkt["MA200"] and not mkt["資料過期"]
        if mkt["資料過期"]:
            market_status = "資料過期，暫停新增部位"
            st.error(f'0050 資料過期（{mkt["日期"]}），大盤濾網暫停放行。')
        elif market_allow_entry:
            market_status = "允許新增部位"
            st.success("🟢 0050 位於 MA50、MA200 之上且均線多頭排列：大盤濾網放行。")
        else:
            market_status = "大盤警戒，暫停新增部位"
            st.warning("🟠 0050 未符合大盤多頭濾網：僅供觀察，不列入可新增部位清單。")
    else:
        st.error(f"0050 分析失敗：{mkt.get('_error', '未知錯誤')}。大盤濾網不放行。")

    st.divider()
    st.subheader("2️⃣ 滾動前 5 大產業動能排行（已套用最低樣本數門檻）")
    if not ind_rank_df.empty:
        st.dataframe(ind_rank_df.head(10), use_container_width=True, hide_index=True)

    st.subheader("3️⃣ 策略訊號與半凱利部位試算")
    if scan_error:
        st.error(f"掃描失敗：{scan_error}")
    elif selected_list is not None and not selected_list.empty:
        mom_col = f"動能報酬({lookback_days}D%)"
        results = []
        for _, row in selected_list.iterrows():
            ticker = f'{row["公司代號"]}.TW'
            data = analyze_close_series(ticker, batch_closes.get(ticker), max_bias_pct, core_tp_mode, fixed_tp_pct, dynamic_r_mult)
            if data and "_error" not in data:
                if tp_mode == "none":
                    data["出一半目標價"] = "— (純抱波段)"
                cp_val = data["還原收盤"]
                sug_shares = math.floor(per_slot_budget / cp_val) if cp_val > 0 else 0
                sug_lots = sug_shares // 1000
                sug_odd = sug_shares % 1000
                data["建議買進股數"] = f"{sug_lots}張 + {sug_odd}股" if sug_lots > 0 else f"{sug_odd}股 (零股)"
                data["預估投入(元)"] = int(sug_shares * cp_val)
                results.append(
                    {
                        "產業別": row["產業別"],
                        "代號": row["公司代號"],
                        "名稱": row["公司簡稱"],
                        "估算市值(億元)": row["估算市值(億元)"],
                        mom_col: row.get(mom_col, 0.0),
                        **data,
                    }
                )

        result_df = pd.DataFrame(results)
        if not result_df.empty:
            over_df = result_df[result_df["_is_entry"] & result_df["_is_overextended"] & ~result_df["資料過期"]].copy()
            valid_df = result_df[result_df["_is_actionable"]].copy()
            action_df = valid_df.iloc[0:0].copy() if (market_filter_enabled and not market_allow_entry) else valid_df.copy()
            warn_df = result_df[result_df["_is_exit_warning"]].copy()
            exit_df = result_df[result_df["_is_exit_confirmed"]].copy()

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("成功分析", f"{len(result_df)} / {len(selected_list)}")
            k2.metric("🟢 可新增部位", len(action_df))
            k3.metric("⚠️ 乖離過大", len(over_df))
            k4.metric("🟠 單日跌破警戒", len(warn_df))
            k5.metric("🚨 確認離場", len(exit_df))

            t_act, t_over, t_warn, t_exit, t_all = st.tabs(
                ["🟢 可新增／重新進場", "⚠️ 乖離過大（勿追高）", "🟠 MA50 跌破警戒", "🚨 確認離場", "📋 鎖定名單總表"]
            )
            act_cols = ["產業別", "代號", "名稱", mom_col, "狀態總覽", "還原收盤", "建議買進股數", "預估投入(元)", "MA50", "距離 MA50 (%)", "日期"]
            with t_act:
                st.dataframe(action_df[act_cols], use_container_width=True, hide_index=True)
            with t_over:
                st.dataframe(over_df[["產業別", "代號", "名稱", mom_col, "狀態總覽", "還原收盤", "MA50", "距離 MA50 (%)", "日期"]], use_container_width=True, hide_index=True)
            with t_warn:
                st.dataframe(warn_df[["產業別", "代號", "名稱", "狀態總覽", "還原收盤", "MA50", "日期"]], use_container_width=True, hide_index=True)
            with t_exit:
                st.dataframe(exit_df[["產業別", "代號", "名稱", "離場訊號", "還原收盤", "MA50", "MA200", "ATR14", "日期"]], use_container_width=True, hide_index=True)
            with t_all:
                all_c = ["產業別", "代號", "名稱", "估算市值(億元)", mom_col, "狀態總覽", "還原收盤", "距離 MA50 (%)", "MA20", "MA50", "MA200", "MA20趨勢", "日期"]
                st.dataframe(result_df[all_c], use_container_width=True, hide_index=True)
    else:
        st.warning("目前尚無符合最低樣本數門檻的滾動名單。")

with tab2:
    st.subheader("💼 持倉監控與執行面板")
    name_map = get_stock_name_map()

    c_in1, c_in2, c_in3, c_in4 = st.columns([1.2, 1.5, 1.2, 1.3])
    with c_in1:
        in_code = st.text_input("股票代號", placeholder="例如：2330", key="in_code").strip()
    with c_in2:
        st.text_input("股票名稱（自動帶入）", value=name_map.get(in_code, "查無此上市代號" if in_code else "等待輸入..."), disabled=True)
    with c_in3:
        in_price = st.number_input("平均進場價", min_value=0.0, value=0.0, step=0.5, format="%.2f", key="in_price")
    with c_in4:
        st.write("")
        st.write("")
        in_sold = st.checkbox("已賣出一半？", value=False, key="in_sold")

    if st.button("➕ 加入 / 更新持倉", type="primary"):
        if in_code in name_map and in_price > 0:
            df_c = st.session_state["holdings_df"].copy()
            df_c["代號"] = df_c["代號"].astype(str).str.strip()
            new_r = {
                "代號": in_code, "名稱": name_map[in_code], "進場價": float(in_price),
                "已賣出一半": bool(in_sold), "持倉狀態": "持有中", "離場日期": "",
                "離場原因": "", "冷卻剩餘交易日": 0,
            }
            if in_code in df_c["代號"].values:
                idx = df_c[df_c["代號"] == in_code].index[0]
                for k, v in new_r.items():
                    df_c.at[idx, k] = v
            else:
                df_c = pd.concat([df_c, pd.DataFrame([new_r])], ignore_index=True)
            st.session_state["holdings_df"] = df_c
            st.rerun()
        else:
            st.warning("⚠️ 請確認已輸入正確的 4 碼上市股票代號與大於 0 的進場價。")

    st.divider()
    h_df = st.session_state["holdings_df"].copy()
    if not h_df.empty:
        m_rows = []
        for _, r in h_df.iterrows():
            code = str(r.get("代號", "")).strip()
            if not code or code == "None":
                continue
            ep = float(r.get("進場價") or 0)
            sold = bool(r.get("已賣出一半", False))
            tk = f"{code}.TW"
            s = batch_closes[tk] if tk in batch_closes else download_batch_closes([tk]).get(tk)
            ana = analyze_close_series(tk, s, max_bias_pct, core_tp_mode, fixed_tp_pct, dynamic_r_mult)
            if "_error" in ana or ep <= 0:
                continue
            cp, ma50_v = ana["還原收盤"], ana["MA50"]
            pnl = (cp - ep) / ep * 100.0
            t_str, t_price = ("— (純抱波段)", 9999999.0) if tp_mode == "none" else (
                f"{ep * (1.0 + (fixed_tp_pct if tp_mode == 'fixed' else max((ep - ma50_v) / ep * 100.0, 2.0) * dynamic_r_mult) / 100.0):.2f}",
                ep * (1.0 + (fixed_tp_pct if tp_mode == "fixed" else max((ep - ma50_v) / ep * 100.0, 2.0) * dynamic_r_mult) / 100.0),
            )
            holding_status = str(r.get("持倉狀態", "持有中"))
            if ana["_is_exit_confirmed"] and holding_status == "持有中":
                sig = f"🚨 {ana['_exit_reason']}：執行全數出清"
                h_df.loc[h_df["代號"].astype(str).str.strip() == code, ["持倉狀態", "離場日期", "離場原因", "冷卻剩餘交易日"]] = [
                    "已離場", ana["日期"], ana["_exit_reason"], 3
                ]
                holding_status = "已離場"
            elif holding_status == "已離場":
                sig = f"⏳ 已離場：冷卻／重新確認（剩餘 {ana['_cooldown_remaining']} 日）"
            elif ana["_is_exit_warning"]:
                sig = "🟠 單日跌破 MA50：警戒"
            elif tp_mode != "none" and (not sold) and cp >= t_price:
                sig = "💰 獲利達標：先賣出 1/2 鎖利！"
            elif sold:
                sig = "🛡️ 已出 1/2：剩餘沿 MA50 續抱"
            else:
                sig = "🟢 趨勢維持中"

            m_rows.append(
                {
                    "代號": code, "名稱": name_map.get(code, r.get("名稱", "")),
                    "進場價": round(ep, 2), "已出一半": "✅" if sold else "❌",
                    "現價": cp, "報酬(%)": round(pnl, 2), "出一半目標價": t_str,
                    "防守 MA50": ma50_v, "持倉狀態": holding_status, "操作建議燈號": sig,
                }
            )
        if m_rows:
            st.session_state["holdings_df"] = h_df
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)

with tab3:
    st.info("此分頁預留給未來的第二套策略。")
