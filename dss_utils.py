"""
dss_utils.py
------------------------------------------------------------
Toàn bộ "bộ não" của Decision Support System:
  1. forecast_demand()   -> dự báo nhu cầu 30 ngày tới (Holt's Linear Exponential
                             Smoothing - một thuật toán time-series kinh điển,
                             tự cài đặt bằng numpy để không phụ thuộc thư viện nặng).
  2. abc_classification() -> phân loại hàng hóa theo mô hình ABC dựa trên giá trị
                             tiêu thụ (consumption value = nhu cầu x đơn giá).
  3. compute_decision()   -> tính Safety Stock, Reorder Point (ROP), EOQ và gắn
                             cờ cảnh báo rủi ro (đứt hàng / đọng vốn).
------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from scipy import stats  # chỉ dùng để tra hệ số Z theo mức phục vụ (service level)


# ---------------------------------------------------------------------------
# 1. DỰ BÁO NHU CẦU (Demand Forecasting) - Holt's Linear Exponential Smoothing
# ---------------------------------------------------------------------------
def holt_forecast(series: np.ndarray, horizon: int = 30, alpha: float = 0.3, beta: float = 0.1):
    """
    Holt's linear trend method (double exponential smoothing).
    series : mảng nhu cầu lịch sử (đã sắp xếp theo thời gian tăng dần)
    horizon: số ngày cần dự báo tới
    alpha  : hệ số làm mượt mức (level)
    beta   : hệ số làm mượt xu hướng (trend)

    Trả về: mảng dự báo `horizon` giá trị (không âm), và (level, trend) cuối cùng.
    """
    series = np.asarray(series, dtype=float)
    series = np.clip(series, 0, None)

    level = series[0]
    trend = series[1] - series[0] if len(series) > 1 else 0.0

    for t in range(1, len(series)):
        last_level = level
        level = alpha * series[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend

    forecast = np.array([max(0, level + (h + 1) * trend) for h in range(horizon)])
    return forecast, level, trend


def forecast_all_skus(sales_df: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """
    Chạy dự báo cho toàn bộ SKU, trả về bảng tổng hợp:
      sku, avg_daily_demand_hist, std_daily_demand_hist,
      forecast_30d_total, forecast_daily_avg
    """
    results = []
    for sku, g in sales_df.groupby("sku"):
        g = g.sort_values("date")
        series = g["units_sold"].values
        fc, level, trend = holt_forecast(series, horizon=horizon)
        results.append({
            "sku": sku,
            "avg_daily_demand_hist": float(np.mean(series)),
            "std_daily_demand_hist": float(np.std(series)),
            "forecast_30d_total": float(np.sum(fc)),
            "forecast_daily_avg": float(np.mean(fc)),
            "trend_per_day": float(trend),
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 2. PHÂN LOẠI ABC (theo giá trị tiêu thụ = nhu cầu dự báo x đơn giá vốn)
# ---------------------------------------------------------------------------
def abc_classification(df: pd.DataFrame) -> pd.DataFrame:
    """
    df cần có cột: consumption_value
    Quy tắc kinh điển: A = 80% giá trị đầu, B = 15% tiếp theo, C = 5% còn lại
    (tính theo % tích lũy giá trị, không phải % số lượng SKU).
    """
    df = df.sort_values("consumption_value", ascending=False).reset_index(drop=True)
    total_value = df["consumption_value"].sum()
    df["cum_value_pct"] = df["consumption_value"].cumsum() / total_value * 100

    def classify(pct):
        if pct <= 80:
            return "A"
        elif pct <= 95:
            return "B"
        else:
            return "C"

    df["abc_class"] = df["cum_value_pct"].apply(classify)
    return df


# ---------------------------------------------------------------------------
# 3. ĐỘNG CƠ RA QUYẾT ĐỊNH: Safety Stock, ROP, EOQ, cờ rủi ro
# ---------------------------------------------------------------------------
SERVICE_LEVEL_Z = {
    "90%": stats.norm.ppf(0.90),
    "95%": stats.norm.ppf(0.95),
    "97.5%": stats.norm.ppf(0.975),
    "99%": stats.norm.ppf(0.99),
}


def compute_decision(row: pd.Series, service_level: str = "95%",
                      lead_time_override: float | None = None) -> dict:
    """
    Tính cho MỘT sản phẩm (row đã gộp đủ thông tin forecast + product master):
      - Safety Stock (SS) = Z * std_daily_demand * sqrt(lead_time)
      - Reorder Point (ROP) = avg_daily_demand * lead_time + SS
      - EOQ = sqrt( (2 * D_year * ordering_cost) / (holding_cost_rate * unit_cost) )
      - Risk flag: so sánh current_stock với ROP và với (forecast_30d_total + SS)
    """
    z = SERVICE_LEVEL_Z.get(service_level, SERVICE_LEVEL_Z["95%"])
    lead_time = lead_time_override if lead_time_override is not None else row["lead_time_days"]

    avg_daily = max(row["forecast_daily_avg"], 0.01)
    std_daily = max(row["std_daily_demand_hist"], 0.01)

    safety_stock = z * std_daily * np.sqrt(lead_time)
    reorder_point = avg_daily * lead_time + safety_stock

    annual_demand = avg_daily * 365
    eoq = np.sqrt((2 * annual_demand * row["ordering_cost"]) /
                   (row["holding_cost_rate"] * row["unit_cost"]))

    days_of_stock_left = row["current_stock"] / avg_daily if avg_daily > 0 else np.inf

    if row["current_stock"] <= reorder_point:
        risk = "🔴 Cần đặt hàng ngay"
    elif days_of_stock_left > 90:
        risk = "🟠 Có nguy cơ đọng vốn"
    else:
        risk = "🟢 Bình thường"

    order_qty = max(0, round(reorder_point + eoq - row["current_stock"])) \
        if row["current_stock"] <= reorder_point else 0

    return {
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
        "eoq": round(eoq, 1),
        "days_of_stock_left": round(days_of_stock_left, 1) if np.isfinite(days_of_stock_left) else None,
        "risk_flag": risk,
        "suggested_order_qty": order_qty,
    }


def build_decision_table(products_df: pd.DataFrame, forecast_df: pd.DataFrame,
                          service_level: str = "95%",
                          lead_time_delta: int = 0) -> pd.DataFrame:
    """Gộp master data + forecast rồi tính quyết định cho toàn bộ SKU."""
    df = products_df.merge(forecast_df, on="sku", how="left")
    df["consumption_value"] = df["forecast_daily_avg"] * df["unit_cost"]
    df = abc_classification(df)

    decisions = []
    for _, row in df.iterrows():
        lt_override = row["lead_time_days"] + lead_time_delta
        lt_override = max(1, lt_override)
        d = compute_decision(row, service_level=service_level, lead_time_override=lt_override)
        decisions.append(d)

    decision_df = pd.DataFrame(decisions)
    return pd.concat([df.reset_index(drop=True), decision_df], axis=1)
