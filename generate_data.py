"""
generate_data.py
------------------------------------------------------------
Sinh dữ liệu giả lập (synthetic data) cho SmartMart:
  - data/products.csv        : danh mục sản phẩm (giá, lead time, tồn kho hiện tại...)
  - data/sales_history.csv   : lịch sử bán hàng 180 ngày gần nhất theo từng SKU

Chạy 1 lần trước khi mở app:
    python generate_data.py
------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

CATEGORIES = ["Đồ uống", "Thực phẩm khô", "Hóa mỹ phẩm", "Đồ gia dụng", "Văn phòng phẩm"]

PRODUCT_NAMES = [
    "Nước suối 500ml", "Sữa tươi 1L", "Mì gói cao cấp", "Gạo ST25 5kg", "Dầu ăn 1L",
    "Bột giặt 3kg", "Nước rửa chén 750ml", "Dầu gội 650ml", "Giấy vệ sinh 10 cuộn",
    "Khăn giấy hộp", "Bàn chải đánh răng", "Kem đánh răng 200g", "Nồi cơm điện 1.8L",
    "Chảo chống dính 26cm", "Bình giữ nhiệt 500ml", "Bút bi Thiên Long", "Vở học sinh 96 trang",
    "Máy tính Casio FX570", "Ổ cắm điện đa năng", "Đèn LED bàn học", "Cà phê hòa tan hộp",
    "Trà túi lọc 25 gói", "Snack khoai tây", "Bánh quy bơ", "Xúc xích tiệt trùng",
]

N = len(PRODUCT_NAMES)

products = pd.DataFrame({
    "sku": [f"SKU{str(i+1).zfill(3)}" for i in range(N)],
    "product_name": PRODUCT_NAMES,
    "category": np.random.choice(CATEGORIES, N),
    "unit_cost": np.round(np.random.uniform(8_000, 350_000, N), -2),          # giá vốn / đơn vị (VND)
    "selling_price_factor": np.round(np.random.uniform(1.2, 1.6, N), 2),      # hệ số lên giá bán
    "lead_time_days": np.random.randint(2, 15, N),                            # thời gian giao hàng NCC
    "current_stock": np.random.randint(0, 400, N),
    "ordering_cost": np.round(np.random.uniform(150_000, 500_000, N), -3),    # chi phí mỗi lần đặt hàng
    "holding_cost_rate": np.round(np.random.uniform(0.15, 0.30, N), 2),       # % giá vốn / năm để giữ hàng
})
products["selling_price"] = np.round(products["unit_cost"] * products["selling_price_factor"], -2)
products.drop(columns=["selling_price_factor"], inplace=True)

# ---- Lịch sử bán hàng 180 ngày, có xu hướng + mùa vụ tuần + nhiễu ngẫu nhiên ----
DAYS = 180
end_date = datetime(2026, 7, 26)
dates = [end_date - timedelta(days=DAYS - 1 - i) for i in range(DAYS)]

rows = []
for _, p in products.iterrows():
    base_demand = np.random.uniform(3, 40)          # nhu cầu nền mỗi ngày
    trend = np.random.uniform(-0.03, 0.05)           # xu hướng tăng/giảm theo ngày
    weekly_pattern = np.random.uniform(1.1, 1.4)     # cuối tuần bán chạy hơn
    noise_scale = base_demand * 0.35

    for t, d in enumerate(dates):
        seasonal = weekly_pattern if d.weekday() >= 5 else 1.0
        demand = base_demand * (1 + trend * t / DAYS) * seasonal
        demand += np.random.normal(0, noise_scale)
        demand = max(0, round(demand))
        # thỉnh thoảng đứt hàng đột biến (demand spike) để tạo bài toán rủi ro
        if np.random.rand() < 0.02:
            demand += np.random.randint(20, 60)
        rows.append({"date": d.strftime("%Y-%m-%d"), "sku": p["sku"], "units_sold": int(demand)})

sales = pd.DataFrame(rows)

products.to_csv("data/products.csv", index=False)
sales.to_csv("data/sales_history.csv", index=False)

print(f"Đã tạo data/products.csv ({len(products)} SKU) và data/sales_history.csv ({len(sales)} dòng).")
