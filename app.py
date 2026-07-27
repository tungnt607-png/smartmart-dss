"""
app.py — SmartMart Inventory & Replenishment DSS
------------------------------------------------------------
Chạy local:
    streamlit run app.py
------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dss_utils import forecast_all_skus, build_decision_table

st.set_page_config(page_title="SmartMart Inventory DSS", layout="wide", page_icon="📦")

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    products = pd.read_csv("data/products.csv")
    sales = pd.read_csv("data/sales_history.csv", parse_dates=["date"])
    return products, sales


@st.cache_data
def run_forecast(sales: pd.DataFrame):
    return forecast_all_skus(sales, horizon=30)


products, sales = load_data()
forecast_df = run_forecast(sales)

# ---------------------------------------------------------------------------
# SIDEBAR — WHAT-IF PARAMETERS
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Tham số Quyết định")
st.sidebar.caption("Điều chỉnh giả định để phân tích What-If")

service_level = st.sidebar.select_slider(
    "Mức phục vụ mong muốn (Service Level)",
    options=["90%", "95%", "97.5%", "99%"],
    value="95%",
)

lead_time_delta = st.sidebar.slider(
    "Thay đổi Lead time so với hiện tại (ngày)",
    min_value=-5, max_value=15, value=0, step=1,
    help="Ví dụ: +5 nghĩa là nhà cung cấp giao chậm hơn 5 ngày so với hiện tại",
)

category_filter = st.sidebar.multiselect(
    "Lọc theo ngành hàng",
    options=sorted(products["category"].unique()),
    default=sorted(products["category"].unique()),
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Ghi chú công thức**\n"
    "- Safety Stock = Z × σ_demand × √Lead time\n"
    "- ROP = Nhu cầu TB/ngày × Lead time + Safety Stock\n"
    "- EOQ = √(2 × D_năm × Chi phí đặt hàng ÷ (Tỷ lệ CP lưu kho × Đơn giá))"
)

# ---------------------------------------------------------------------------
# DECISION ENGINE
# ---------------------------------------------------------------------------
decision_df = build_decision_table(
    products, forecast_df, service_level=service_level, lead_time_delta=lead_time_delta
)
decision_df = decision_df[decision_df["category"].isin(category_filter)]

# ---------------------------------------------------------------------------
# HEADER + KPI
# ---------------------------------------------------------------------------
st.title("📦 SmartMart — Smart Inventory & Replenishment DSS")
st.caption("Hệ thống hỗ trợ ra quyết định tối ưu hóa tồn kho & dự báo nhu cầu bán lẻ")

col1, col2, col3, col4 = st.columns(4)
n_urgent = (decision_df["risk_flag"] == "🔴 Cần đặt hàng ngay").sum()
n_overstock = (decision_df["risk_flag"] == "🟠 Có nguy cơ đọng vốn").sum()
n_ok = (decision_df["risk_flag"] == "🟢 Bình thường").sum()
total_value = (decision_df["current_stock"] * decision_df["unit_cost"]).sum()

col1.metric("🔴 SKU cần nhập ngay", int(n_urgent))
col2.metric("🟠 SKU nguy cơ đọng vốn", int(n_overstock))
col3.metric("🟢 SKU bình thường", int(n_ok))
col4.metric("💰 Tổng giá trị tồn kho hiện tại", f"{total_value:,.0f} đ")

st.divider()

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dashboard & ABC", "📈 Dự báo nhu cầu", "🧮 Decision Engine", "🔀 What-If Analysis"]
)

# --- TAB 1: DASHBOARD -------------------------------------------------------
with tab1:
    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader("Phân loại ABC theo giá trị tiêu thụ")
        abc_summary = decision_df.groupby("abc_class").agg(
            so_sku=("sku", "count"),
            gia_tri=("consumption_value", "sum"),
        ).reset_index()
        fig_abc = px.pie(abc_summary, names="abc_class", values="gia_tri",
                          color="abc_class",
                          color_discrete_map={"A": "#d62728", "B": "#ff7f0e", "C": "#2ca02c"},
                          title="Tỷ trọng giá trị tiêu thụ theo hạng ABC")
        st.plotly_chart(fig_abc, use_container_width=True)

    with c2:
        st.subheader("Doanh số 180 ngày gần nhất (toàn hệ thống)")
        daily_sales = sales.merge(products[["sku", "unit_cost"]], on="sku")
        daily_sales["revenue"] = daily_sales["units_sold"] * daily_sales["unit_cost"]
        daily_total = daily_sales.groupby("date")["revenue"].sum().reset_index()
        fig_sales = px.line(daily_total, x="date", y="revenue", title="Doanh số theo ngày (VND)")
        st.plotly_chart(fig_sales, use_container_width=True)

    st.subheader("Lịch sử tồn kho / bán hàng theo từng SKU")
    sel_sku = st.selectbox("Chọn SKU để xem chi tiết", decision_df["sku"].unique())
    hist = sales[sales["sku"] == sel_sku].sort_values("date")
    fig_hist = px.bar(hist, x="date", y="units_sold",
                       title=f"Lịch sử bán hàng — {sel_sku} "
                             f"({products.loc[products.sku==sel_sku,'product_name'].values[0]})")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Bảng phân loại ABC chi tiết")
    st.dataframe(
        decision_df[["sku", "product_name", "category", "abc_class",
                     "consumption_value", "cum_value_pct"]]
        .sort_values("consumption_value", ascending=False)
        .style.format({"consumption_value": "{:,.0f}", "cum_value_pct": "{:.1f}%"}),
        use_container_width=True, height=350,
    )

# --- TAB 2: FORECASTING ------------------------------------------------------
with tab2:
    st.subheader("Dự báo nhu cầu 30 ngày tới (Holt's Linear Exponential Smoothing)")
    st.caption(
        "Mô hình Holt (double exponential smoothing) học từ mức nền (level) và xu hướng (trend) "
        "trong 180 ngày lịch sử để ngoại suy nhu cầu 30 ngày kế tiếp cho từng SKU."
    )

    sel_sku2 = st.selectbox("Chọn SKU để xem dự báo", decision_df["sku"].unique(), key="fc_sku")
    from dss_utils import holt_forecast

    hist2 = sales[sales["sku"] == sel_sku2].sort_values("date")
    series = hist2["units_sold"].values
    fc, level, trend = holt_forecast(series, horizon=30)

    future_dates = pd.date_range(hist2["date"].max() + pd.Timedelta(days=1), periods=30)
    plot_df = pd.concat([
        pd.DataFrame({"date": hist2["date"], "value": hist2["units_sold"], "type": "Lịch sử thực tế"}),
        pd.DataFrame({"date": future_dates, "value": fc, "type": "Dự báo 30 ngày"}),
    ])
    fig_fc = px.line(plot_df, x="date", y="value", color="type",
                      title=f"Dự báo nhu cầu — {sel_sku2}")
    st.plotly_chart(fig_fc, use_container_width=True)

    row = decision_df[decision_df["sku"] == sel_sku2].iloc[0]
    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Nhu cầu TB lịch sử / ngày", f"{row['avg_daily_demand_hist']:.1f}")
    fc2.metric("Nhu cầu TB dự báo / ngày", f"{row['forecast_daily_avg']:.1f}")
    fc3.metric("Tổng nhu cầu dự báo 30 ngày", f"{row['forecast_30d_total']:.0f}")

    st.subheader("Bảng dự báo toàn bộ SKU")
    st.dataframe(
        decision_df[["sku", "product_name", "avg_daily_demand_hist",
                     "forecast_daily_avg", "forecast_30d_total"]]
        .style.format({"avg_daily_demand_hist": "{:.1f}", "forecast_daily_avg": "{:.1f}",
                        "forecast_30d_total": "{:.0f}"}),
        use_container_width=True, height=350,
    )

# --- TAB 3: DECISION ENGINE ---------------------------------------------------
with tab3:
    st.subheader("Đề xuất nhập hàng & cảnh báo rủi ro")
    st.caption(
        f"Đang tính theo mức phục vụ {service_level}, lead time điều chỉnh "
        f"{'+' if lead_time_delta >= 0 else ''}{lead_time_delta} ngày so với hiện tại."
    )

    risk_filter = st.multiselect(
        "Lọc theo mức cảnh báo",
        options=["🔴 Cần đặt hàng ngay", "🟠 Có nguy cơ đọng vốn", "🟢 Bình thường"],
        default=["🔴 Cần đặt hàng ngay", "🟠 Có nguy cơ đọng vốn"],
    )
    view = decision_df[decision_df["risk_flag"].isin(risk_filter)].sort_values(
        "risk_flag"
    )

    st.dataframe(
        view[["sku", "product_name", "category", "abc_class", "current_stock",
              "lead_time_days", "safety_stock", "reorder_point", "eoq",
              "suggested_order_qty", "days_of_stock_left", "risk_flag"]]
        .rename(columns={
            "current_stock": "Tồn kho hiện tại", "lead_time_days": "Lead time gốc (ngày)",
            "safety_stock": "Safety Stock", "reorder_point": "ROP",
            "eoq": "EOQ", "suggested_order_qty": "SL đề xuất nhập",
            "days_of_stock_left": "Số ngày còn hàng", "risk_flag": "Cảnh báo",
        }),
        use_container_width=True, height=450,
    )

    st.download_button(
        "⬇️ Tải bảng đề xuất nhập hàng (CSV)",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name="de_xuat_nhap_hang.csv",
        mime="text/csv",
    )

# --- TAB 4: WHAT-IF ------------------------------------------------------------
with tab4:
    st.subheader("Phân tích What-If cho từng SKU")
    st.caption("So sánh Safety Stock / ROP hiện tại vs. sau khi thay đổi Lead time & Service Level")

    sel_sku3 = st.selectbox("Chọn SKU", decision_df["sku"].unique(), key="whatif_sku")

    base_row = products.merge(forecast_df, on="sku").set_index("sku").loc[sel_sku3]
    base_row["consumption_value"] = base_row["forecast_daily_avg"] * base_row["unit_cost"]

    from dss_utils import compute_decision

    colA, colB = st.columns(2)
    with colA:
        st.markdown("##### Kịch bản hiện tại (baseline)")
        base_decision = compute_decision(base_row, service_level="95%",
                                          lead_time_override=base_row["lead_time_days"])
        st.json({
            "Lead time (ngày)": int(base_row["lead_time_days"]),
            "Service level": "95%",
            **{k: v for k, v in base_decision.items()},
        })

    with colB:
        st.markdown("##### Kịch bản What-If (theo tham số bên sidebar)")
        wi_lt = max(1, base_row["lead_time_days"] + lead_time_delta)
        wi_decision = compute_decision(base_row, service_level=service_level,
                                        lead_time_override=wi_lt)
        st.json({
            "Lead time (ngày)": int(wi_lt),
            "Service level": service_level,
            **{k: v for k, v in wi_decision.items()},
        })

    delta_ss = wi_decision["safety_stock"] - base_decision["safety_stock"]
    delta_rop = wi_decision["reorder_point"] - base_decision["reorder_point"]
    st.info(
        f"➡️ Nếu Lead time thay đổi {lead_time_delta:+d} ngày và mức phục vụ đổi thành "
        f"{service_level}: **Safety Stock thay đổi {delta_ss:+.1f} đơn vị**, "
        f"**Reorder Point thay đổi {delta_rop:+.1f} đơn vị**."
    )

    lt_range = list(range(1, 25))
    what_if_curve = []
    for lt in lt_range:
        d = compute_decision(base_row, service_level=service_level, lead_time_override=lt)
        what_if_curve.append({"lead_time": lt, "safety_stock": d["safety_stock"],
                               "reorder_point": d["reorder_point"]})
    curve_df = pd.DataFrame(what_if_curve)
    fig_curve = px.line(curve_df, x="lead_time", y=["safety_stock", "reorder_point"],
                         markers=True,
                         title=f"Độ nhạy Safety Stock & ROP theo Lead time — {sel_sku3}")
    st.plotly_chart(fig_curve, use_container_width=True)

st.divider()
st.caption("Đồ án môn Hệ thống Hỗ trợ Ra quyết định — SmartMart DSS Demo · Dữ liệu mô phỏng.")
