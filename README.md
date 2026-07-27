# SmartMart — Smart Inventory & Replenishment DSS

Hệ thống hỗ trợ ra quyết định tối ưu hóa tồn kho & dự báo nhu cầu bán lẻ cho SmartMart.

## Cấu trúc project
```
smartmart-dss/
├── app.py              # Streamlit app chính (Dashboard, Forecast, Decision Engine, What-If)
├── dss_utils.py         # Forecasting (Holt's method), ABC classification, EOQ/ROP/Safety Stock
├── generate_data.py     # Sinh dữ liệu mô phỏng (chạy 1 lần trước khi mở app)
├── requirements.txt
├── data/
│   ├── products.csv
│   └── sales_history.csv
└── README.md
```

## Chạy local
```bash
conda create -n smartmart python=3.11 -y
conda activate smartmart
pip install -r requirements.txt
python generate_data.py      # tạo data/products.csv & data/sales_history.csv
streamlit run app.py
```
Mở trình duyệt tại http://localhost:8501

## Deploy lên Streamlit Community Cloud (miễn phí)
1. Tạo repo GitHub, push toàn bộ thư mục này (bao gồm cả folder `data/` đã sinh sẵn).
2. Vào https://share.streamlit.io → **New app** → chọn repo/branch → Main file path: `app.py`.
3. Streamlit Cloud tự cài `requirements.txt` và chạy → nhận Live URL dạng
   `https://<ten-app>.streamlit.app`.
