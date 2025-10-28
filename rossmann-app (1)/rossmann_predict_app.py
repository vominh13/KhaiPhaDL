import os
import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template_string, send_file
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from datetime import datetime
import csv
from pandas.tseries.offsets import MonthEnd

# ======================================
# ⚙️  CẤU HÌNH
# ======================================
TRAIN_CSV = "./train.csv"
STORE_CSV = "./store.csv"
MODEL_PATH = "./model.pkl"
PRED_LOG = "./predictions.csv"
APP_PORT = 5000

app = Flask(__name__)

# ======================================
# 🧾 HÀM LƯU DỰ ĐOÁN
# ======================================
PRED_FIELDS = [
    "timestamp", "source",
    "Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday",
    "CompetitionDistance", "Promo2", "Date",
    "StoreType", "Assortment",
    "prediction", "model_note"
]

def save_prediction(record: dict):
    """Ghi 1 dự đoán vào predictions.csv"""
    is_new = not os.path.exists(PRED_LOG)
    row = {k: record.get(k, "") for k in PRED_FIELDS}
    if not row["timestamp"]:
        row["timestamp"] = datetime.now().isoformat()
    with open(PRED_LOG, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)

def get_pred_count():
    """Đếm số dòng trong log"""
    if not os.path.exists(PRED_LOG):
        return 0
    with open(PRED_LOG, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1

# ======================================
# 📘 HÀM LOAD DATA + TRAIN MODEL
# ======================================
def load_data_and_train():
    print("Reading CSVs...")
    train = pd.read_csv(TRAIN_CSV)
    store = pd.read_csv(STORE_CSV)
    df = pd.merge(train, store, on="Store", how="left")

    # basic feature engineering: ensure Date -> Year/Month
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month

    # select and dropna (keep rows with Sales and basic fields)
    cols_needed = [
        "Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday",
        "Sales", "CompetitionDistance", "Promo2", "Year", "Month",
        "StoreType", "Assortment"
    ]
    for c in cols_needed:
        if c not in df.columns:
            df[c] = 0 if c not in ["StoreType", "Assortment"] else "missing"

    df_model = df[cols_needed].dropna()

    # split
    X = df_model.drop("Sales", axis=1)
    y = df_model["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

    numeric_feats = ["Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2", "Year", "Month"]
    categorical_feats = ["StoreType", "Assortment"]

    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[("encoder", OneHotEncoder(handle_unknown="ignore"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_feats),
            ("cat", categorical_transformer, categorical_feats),
        ],
        remainder='drop'
    )

    # model nhẹ để tránh OOM
    model = RandomForestRegressor(
        n_estimators=20,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    print("Training model (this may take ~1-2 minutes depending on machine)...")
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")
    return pipeline

# ======================================
# 🚀 LOAD/BUILD MODEL
# ======================================
def load_model():
    if os.path.exists(MODEL_PATH):
        print(f"Loaded model from {MODEL_PATH}")
        return joblib.load(MODEL_PATH), f"Loaded model from {MODEL_PATH}"
    else:
        # if train/store csv exist, train, else fallback
        if os.path.exists(TRAIN_CSV) and os.path.exists(STORE_CSV):
            print("No model found, training new one...")
            m = load_data_and_train()
            return m, "Trained new model"
        else:
            print("No model and no train/store CSVs found. App will run but return baseline.")
            return None, "No model: baseline only"

model, model_note = load_model()
fallback_median = 5773.0

# ======================================
# 🧰 HELPER: chuẩn hoá payload -> DataFrame có Year/Month + defaults
# ======================================
def build_input_df(payload: dict):
    p = dict(payload)  # copy
    # Normalize keys: accept both lower/upper
    date_val = p.get("Date") or p.get("date") or ""
    try:
        if date_val:
            d = pd.to_datetime(date_val)
            p["Year"] = int(d.year)
            p["Month"] = int(d.month)
        else:
            # default to today
            d = pd.Timestamp.today()
            p["Year"] = int(d.year)
            p["Month"] = int(d.month)
    except Exception:
        p["Year"] = p.get("Year", 2015)
        p["Month"] = p.get("Month", 1)

    # required numeric
    req_num = ["Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2", "Year", "Month"]
    for col in req_num:
        val = p.get(col, "")
        if val is None or val == "":
            p[col] = 1 if col == "Store" else 0
        # ensure numeric types
        try:
            if col in ["Store", "Year", "Month"]:
                p[col] = int(float(p[col]))
            else:
                p[col] = float(p[col])
        except Exception:
            p[col] = 1 if col == "Store" else 0

    # categorical defaults
    for col in ["StoreType", "Assortment"]:
        v = p.get(col, "")
        p[col] = str(v) if v not in [None, ""] else "missing"

    # Build DataFrame in expected column order
    X = pd.DataFrame([{
        "Store": p["Store"],
        "DayOfWeek": p["DayOfWeek"],
        "Open": p["Open"],
        "Promo": p["Promo"],
        "SchoolHoliday": p["SchoolHoliday"],
        "CompetitionDistance": p["CompetitionDistance"],
        "Promo2": p["Promo2"],
        "Year": p["Year"],
        "Month": p["Month"],
        "StoreType": p["StoreType"],
        "Assortment": p["Assortment"]
    }])
    return X, p

# ======================================
# 🧮 DỰ ĐOÁN 1 NGÀY
# ======================================
def predict_sales(payload):
    X, p = build_input_df(payload)
    if model is None:
        # fallback baseline
        return round(float(fallback_median), 2)
    pred = model.predict(X)[0]
    return round(float(pred), 2)

# ======================================
# 🔮 TÍNH TỔNG CHO KHOẢNG THỜI GIAN (6m/12m)
# ======================================
def _build_daily_features_for_range(base_payload, start_date, end_date):
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    rows = []
    for d in dates:
        row = {
            "Store": float(base_payload.get("Store", 1)),
            "DayOfWeek": float(d.isoweekday()),  # 1..7
            "Open": float(base_payload.get("Open", 1)),
            "Promo": float(base_payload.get("Promo", 0)),
            "SchoolHoliday": float(base_payload.get("SchoolHoliday", 0)),
            "CompetitionDistance": float(base_payload.get("CompetitionDistance", 1000)),
            "Promo2": float(base_payload.get("Promo2", 0)),
            "Year": int(d.year),
            "Month": int(d.month),
            "StoreType": str(base_payload.get("StoreType", "missing")),
            "Assortment": str(base_payload.get("Assortment", "missing")),
            "Date": d.strftime("%Y-%m-%d")
        }
        rows.append(row)
    return pd.DataFrame(rows)

def forecast_sum(base_payload, months=6):
    # determine start date (use provided Date or today)
    start = None
    if base_payload.get("Date"):
        try:
            start = pd.to_datetime(base_payload.get("Date"))
        except Exception:
            start = pd.Timestamp.today()
    else:
        start = pd.Timestamp.today()
    # end = last day of month after `months` months from start
    end = (start + MonthEnd(months)).normalize()
    df_days = _build_daily_features_for_range(base_payload, start_date=start.normalize(), end_date=end)
    cols_order = ["Store","DayOfWeek","Open","Promo","SchoolHoliday","CompetitionDistance","Promo2","Year","Month","StoreType","Assortment"]
    X = df_days[cols_order]
    if model is None:
        # baseline: use fallback_median per day
        df_days["pred"] = fallback_median
    else:
        df_days["pred"] = model.predict(X)
    total = float(df_days["pred"].sum())
    return df_days, round(total, 2)

# ======================================
# 🖥️ GIAO DIỆN HTML (có hướng dẫn)
# ======================================
INDEX_HTML = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <title>Dự đoán doanh thu Rossmann</title>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
    <style>
      body { background: #f8f9fa; }
      .card { border-radius: 10px; }
    </style>
</head>
<body>
<div class="container py-4">
    <div class="card shadow p-4">
        <h3 class="mb-3">Dự đoán doanh thu (Sales) - Rossmann</h3>

        <!-- Toggle hướng dẫn -->
        <button class="btn btn-outline-info mb-3" type="button" onclick="toggleGuide()">📘 Hướng dẫn nhập dữ liệu</button>

        <!-- Hộp hướng dẫn (ẩn/mở) -->
        <div id="guideBox" class="alert alert-info" style="display:none;">
            <h5 class="mb-2">Cách điền (quick guide)</h5>
            <ul class="mb-1">
                <li><b>Store</b>: ID cửa hàng (số nguyên). Ví dụ: <code>1</code> hoặc <code>20</code>.</li>
                <li><b>DayOfWeek</b>: Thứ trong tuần (1 = Thứ Hai ... 7 = Chủ nhật).</li>
                <li><b>Promo</b>: Có chương trình khuyến mãi (1 = Có, 0 = Không).</li>
                <li><b>Open</b>: Cửa hàng mở cửa (1 = Mở, 0 = Đóng).</li>
                <li><b>CompetitionDistance</b>: Khoảng cách đến đối thủ gần nhất (mét). Nếu không biết, để <code>1000</code>.</li>
                <li><b>Promo2</b>: Tham gia chương trình khuyến mãi dài hạn (1 = Có, 0 = Không).</li>
                <li><b>SchoolHoliday</b>: Kỳ nghỉ học (1 = Có, 0 = Không).</li>
                <li><b>Date</b>: Ngày bắt đầu dự đoán (YYYY-MM-DD). Nếu để trống sẽ dùng ngày hôm nay.</li>
                <li><b>StoreType</b>: Loại cửa hàng (ví dụ <code>a</code>, <code>b</code>, <code>c</code>, <code>d</code>) — nếu không biết để <code>a</code>.</li>
                <li><b>Assortment</b>: Phân loại hàng (ví dụ <code>a</code>, <code>b</code>, <code>c</code>) — nếu không rõ để <code>a</code>.</li>
            </ul>
            <small class="text-muted">Ghi chú: Dự báo 6/12 tháng là ước tính đơn giản, giả định các feature giữ nguyên theo input.</small>
        </div>

        <!-- FORM nhập -->
        <form action="/predict" method="post" class="row g-3 mt-2">
            <div class="col-md-2"><input name="Store" placeholder="Store" class="form-control" required></div>
            <div class="col-md-2"><input name="DayOfWeek" placeholder="DayOfWeek (1-7)" class="form-control" required></div>
            <div class="col-md-2"><input name="Promo" placeholder="Promo (0/1)" class="form-control" required></div>
            <div class="col-md-2"><input name="Open" placeholder="Open (0/1)" class="form-control" required></div>
            <div class="col-md-2"><input name="CompetitionDistance" placeholder="CompetitionDistance" class="form-control" required></div>
            <div class="col-md-2"><input name="Promo2" placeholder="Promo2 (0/1)" class="form-control" required></div>

            <div class="col-md-2"><input name="StateHoliday" placeholder="StateHoliday (0/1)" class="form-control" value="0"></div>
            <div class="col-md-2"><input name="SchoolHoliday" placeholder="SchoolHoliday (0/1)" class="form-control" required></div>
            <div class="col-md-3"><input name="Date" type="date" class="form-control"></div>
            <div class="col-md-3"><input name="StoreType" placeholder="StoreType (a/b/c/d)" class="form-control" value="a"></div>
            <div class="col-md-3"><input name="Assortment" placeholder="Assortment (a/b/c)" class="form-control" value="a"></div>

            <div class="col-md-12 mt-3">
                <button type="submit" class="btn btn-primary">Dự đoán</button>
                <a href="/api/predictions/download" class="btn btn-secondary">Tải log</a>
                <button type="button" onclick="clearLog()" class="btn btn-danger">Xóa log</button>
            </div>
        </form>

        {% if prediction %}
        <hr>
        <h5>Kết quả</h5>
        <p><strong>Dự đoán doanh thu cho 1 ngày:</strong> <span class="h5">{{ prediction }}</span></p>

        <h6 class="mt-3">Ước tính tổng (naive, giữ các feature giống input):</h6>
        <ul>
          <li><strong>6 tháng:</strong> {{ total_6m }}</li>
          <li><strong>12 tháng:</strong> {{ total_12m }}</li>
        </ul>
        <small class="text-muted">Ghi chú: để có forecast chính xác hơn cần model time-series + thông tin lịch promo/open.</small>
        {% endif %}

        <div class="alert alert-info mt-3"> {{ note }} | Đã lưu {{ pred_count }} lần dự đoán</div>
    </div>
</div>

<script>
function toggleGuide() {
  const box = document.getElementById("guideBox");
  box.style.display = box.style.display === "none" ? "block" : "none";
}
async function clearLog() {
    if (confirm("Xóa toàn bộ log dự đoán?")) {
        const res = await fetch('/api/predictions/clear', {method: 'POST'});
        if (res.ok) alert("Đã xóa log!");
        location.reload();
    }
}
</script>
</body>
</html>
"""

# ======================================
# 🌐 ROUTES
# ======================================
@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML, prediction=None, total_6m=None, total_12m=None, note=model_note, pred_count=get_pred_count())

@app.route("/predict", methods=["POST"])
def predict_form():
    # collect form input
    payload = {k: request.form.get(k, "") for k in request.form.keys()}
    # cast numeric
    for f in ["Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2"]:
        try:
            payload[f] = float(payload.get(f, 0))
        except:
            payload[f] = 0
    # ensure categorical
    payload["StoreType"] = payload.get("StoreType", "") or "missing"
    payload["Assortment"] = payload.get("Assortment", "") or "missing"
    # date default
    date_in = request.form.get("Date", "")
    if date_in:
        payload["Date"] = date_in
    else:
        payload["Date"] = pd.Timestamp.today().strftime("%Y-%m-%d")

    # single day prediction (uses model/pipeline)
    daily_pred = predict_sales(payload)

    # forecast sums
    df6, total_6m = forecast_sum(payload, months=6)
    df12, total_12m = forecast_sum(payload, months=12)

    # save single-day record (you can also choose to save totals)
    record = {
        **payload,
        "source": "form",
        "prediction": daily_pred,
        "model_note": model_note
    }
    save_prediction(record)

    return render_template_string(INDEX_HTML,
                                  prediction=daily_pred,
                                  total_6m=total_6m,
                                  total_12m=total_12m,
                                  note=model_note,
                                  pred_count=get_pred_count())

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    # ensure numeric keys maybe missing
    for f in ["Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "CompetitionDistance", "Promo2"]:
        try:
            payload[f] = float(payload.get(f, 0))
        except:
            payload[f] = 0
    payload["StoreType"] = payload.get("StoreType", "missing") or "missing"
    payload["Assortment"] = payload.get("Assortment", "missing") or "missing"
    payload["Date"] = payload.get("Date", pd.Timestamp.today().strftime("%Y-%m-%d"))

    daily_pred = predict_sales(payload)
    df6, total_6m = forecast_sum(payload, months=6)
    df12, total_12m = forecast_sum(payload, months=12)

    record = {
        **payload,
        "source": "api",
        "prediction": daily_pred,
        "model_note": model_note
    }
    save_prediction(record)

    return jsonify({
        "prediction": daily_pred,
        "total_6m": total_6m,
        "total_12m": total_12m,
        "note": model_note
    })

@app.route("/api/predictions/download", methods=["GET"])
def download_predictions():
    if not os.path.exists(PRED_LOG):
        return jsonify({"error": "No predictions yet"}), 404
    return send_file(PRED_LOG, as_attachment=True)

@app.route("/api/predictions/clear", methods=["POST"])
def clear_predictions():
    # Thay vì xóa file hoàn toàn, ghi lại file mới chỉ với header
    try:
        # tạo file mới với header
        with open(PRED_LOG, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=PRED_FIELDS)
            writer.writeheader()
        return jsonify({"status": "cleared"})
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)}), 500

# ======================================
# 🏁 RUN APP
# ======================================
if __name__ == "__main__":
    print("Starting app...")
    app.run(host="0.0.0.0", port=APP_PORT, debug=True)
