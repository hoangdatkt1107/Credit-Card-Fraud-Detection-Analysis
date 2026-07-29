import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_recall_curve

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(PROJECT_DIR, "data", "raw", "fraudTest.csv")
MODEL_TXT = os.path.join(PROJECT_DIR, "models", "fraud_detection_model.txt")
OUT_DIR = os.path.join(PROJECT_DIR, "tableau")

FEATURES = [
    "distance_from_home",
    "transactions_last_24h",
    "spend_last_24h",
    "amt_to_avg_amt_ratio",
    "hour_of_day",
    "user_age",
    "category_risk_score",
]
# Feature engineering — copied verbatim from main.ipynb so numbers match the report
class clean_and_prepare_data:
    def __init__(self, data, dropping_list):
        self.data = data.copy()
        self.dropping_list = dropping_list if isinstance(dropping_list, list) else [dropping_list]

    def _convert_datatype(self):
        self.data["trans_date_trans_time"] = pd.to_datetime(self.data["trans_date_trans_time"])
        self.data["dob"] = pd.to_datetime(self.data["dob"])

    def _drop_unnecessary_features(self):
        for element in self.dropping_list:
            if element in self.data.columns:
                self.data.drop(columns=[element], inplace=True)

    def _normalize_columns_name(self):
        self.data.columns = [col.strip().lower() for col in self.data.columns]

    def _drop_na(self):
        self.data.dropna(how="all", inplace=True)

    def execute_all(self):
        self._convert_datatype()
        self._drop_unnecessary_features()
        self._normalize_columns_name()
        self._drop_na()
        return self.data

class GeoUtils:
    EARTH_RADIUS_MILES = 3956
    EARTH_RADIUS_KM = 6371

    @staticmethod
    def haversine_distance(lat1, lon1, lat2, lon2, unit="miles"):
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        radius = GeoUtils.EARTH_RADIUS_MILES if unit == "miles" else GeoUtils.EARTH_RADIUS_KM
        return radius * c

class process_metrics:
    def __init__(self, data):
        self.data = data.copy()
        self.data.sort_values(by=["cc_num", "trans_date_trans_time"], inplace=True)

    def _caculate_distance_from_home(self):
        self.data["distance_from_home"] = GeoUtils.haversine_distance(
            self.data["lat"], self.data["long"],
            self.data["merch_lat"], self.data["merch_long"], unit="km",
        )
        return self.data

    def _build_velocity_symptoms(self):
        rolling_stats = (
            self.data.groupby("cc_num")
            .rolling(window="24h", on="trans_date_trans_time")["amt"]
            .agg(["count", "sum"])
        )
        rolling_stats.columns = ["transactions_last_24h", "spend_last_24h"]
        self.data["transactions_last_24h"] = rolling_stats["transactions_last_24h"].values
        self.data["spend_last_24h"] = rolling_stats["spend_last_24h"].values

    def _build_amt_to_avg_amt_ratio(self):
        self.data["valid_amt"] = np.where(self.data["is_fraud"] == 0, self.data["amt"], np.nan)
        card_num = self.data.groupby("cc_num")
        self.data["historical_avg_amt"] = card_num["valid_amt"].transform(
            lambda x: x.expanding().mean().shift(1)
        )
        self.data["historical_avg_amt"] = self.data.groupby("cc_num")["historical_avg_amt"].transform(
            lambda x: x.ffill()
        )
        median_first_transaction = (
            self.data[self.data["is_fraud"] == 0].groupby("cc_num")["amt"].first().median()
        )
        self.data["historical_avg_amt"] = self.data["historical_avg_amt"].fillna(median_first_transaction)
        self.data["amt_to_avg_amt_ratio"] = self.data["amt"] / self.data["historical_avg_amt"]
        self.data.drop(columns=["valid_amt"], inplace=True)

    def _extract_hour_of_day(self):
        self.data["hour_of_day"] = self.data["trans_date_trans_time"].dt.hour

    def _extract_user_age(self):
        self.data["user_age"] = (
            (self.data["trans_date_trans_time"] - self.data["dob"]).dt.days / 365.25
        ).apply(np.floor)

    def _build_target_encoding_for_category(self, train_indices, smoothing=10):
        global_mean = self.data.loc[train_indices, "is_fraud"].mean()
        train_data = self.data.loc[train_indices]
        agg = train_data.groupby("category")["is_fraud"].agg(["count", "sum"])
        smooth_risk = (agg["sum"] + smoothing * global_mean) / (agg["count"] + smoothing)
        self.data["category_risk_score"] = self.data["category"].map(smooth_risk).fillna(global_mean)

    def execute_all(self, train_indices=None):
        self._caculate_distance_from_home()
        self._build_velocity_symptoms()
        self._build_amt_to_avg_amt_ratio()
        self._extract_hour_of_day()
        self._extract_user_age()
        if train_indices is not None:
            self._build_target_encoding_for_category(train_indices)
        return self.data

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("1/6  Loading raw transactions ...")
    df = pd.read_csv(RAW_CSV)

    # Keep the descriptive columns Tableau needs (state / category / merchant)
    dropping_list = ["Unnamed: 0", "first", "last", "street", "trans_num", "unix_time"]
    clean_data = clean_and_prepare_data(df, dropping_list).execute_all()

    print("2/6  Re-creating the notebook train/test split ...")
    train_idx, test_idx = train_test_split(
        clean_data.index, test_size=0.2, stratify=clean_data["is_fraud"], random_state=42
    )

    print("3/6  Engineering behavioural features ...")
    data = process_metrics(clean_data).execute_all(train_indices=train_idx)

    print("4/6  Scoring the held-out test set with the saved LightGBM model ...")
    booster = lgb.Booster(model_file=MODEL_TXT)
    order = [f for f in booster.feature_name()] or FEATURES
    X_test = data.loc[test_idx, order]
    y_test = data.loc[test_idx, "is_fraud"]
    y_prob = booster.predict(X_test)
    print(f"     PR-AUC on test set: {average_precision_score(y_test, y_prob):.4f}")

    data["fraud_prob"] = np.nan
    data.loc[test_idx, "fraud_prob"] = y_prob
    data["dataset_split"] = "Train"
    data.loc[test_idx, "dataset_split"] = "Test (held-out)"

    # fact table
    print("5/6  Building fact_transactions.csv ...")
    data = data.sort_values(["cc_num", "trans_date_trans_time"])
    data["card_id"] = "CARD_" + (
        data["cc_num"].astype("category").cat.codes + 1
    ).astype(str).str.zfill(4)
    data["merchant"] = data["merchant"].str.replace("^fraud_", "", regex=True)
    data["fraud_label"] = np.where(data["is_fraud"] == 1, "Fraudulent", "Legitimate")
    data["age_group"] = pd.cut(
        data["user_age"], bins=[0, 30, 50, 100], labels=["Under 30", "31-50", "Over 50"]
    )
    data["avg_spend_per_tx_24h"] = data["spend_last_24h"] / data["transactions_last_24h"]
    data["attack_phase"] = np.select(
        [
            (data["is_fraud"] == 1) & (data["amt_to_avg_amt_ratio"] < 2),
            (data["is_fraud"] == 1) & (data["amt_to_avg_amt_ratio"] > 5),
            data["is_fraud"] == 1,
        ],
        ["Phase 1 - Card testing", "Phase 2 - Main attack", "Fraud - transitional"],
        default="Legitimate",
    )
    data["risk_tier"] = np.select(
        [data["fraud_prob"] >= 0.8, data["fraud_prob"] >= 0.5, data["fraud_prob"].notna()],
        ["3 - High (block + agent)", "2 - Medium (step-up auth)", "1 - Low (seamless approve)"],
        default="Not scored (train)",
    )
    data["day_of_week"] = data["trans_date_trans_time"].dt.day_name()
    data["is_night"] = np.where(data["hour_of_day"].isin([22, 23, 0, 1, 2, 3]), "Night 22:00-03:59", "Day")

    fact = pd.DataFrame({
        "transaction_datetime": data["trans_date_trans_time"],
        "card_id": data["card_id"],
        "merchant": data["merchant"],
        "category": data["category"],
        "state": data["state"],
        "city": data["city"],
        "gender": data["gender"],
        "job": data["job"],
        "amt": data["amt"].round(2),
        "home_lat": data["lat"].round(5),
        "home_long": data["long"].round(5),
        "merch_lat": data["merch_lat"].round(5),
        "merch_long": data["merch_long"].round(5),
        "distance_from_home_km": data["distance_from_home"].round(2),
        "transactions_last_24h": data["transactions_last_24h"].astype(int),
        "spend_last_24h": data["spend_last_24h"].round(2),
        "avg_spend_per_tx_24h": data["avg_spend_per_tx_24h"].round(2),
        "historical_avg_amt": data["historical_avg_amt"].round(2),
        "amt_to_avg_amt_ratio": data["amt_to_avg_amt_ratio"].round(4),
        "hour_of_day": data["hour_of_day"],
        "day_of_week": data["day_of_week"],
        "is_night": data["is_night"],
        "user_age": data["user_age"].astype(int),
        "age_group": data["age_group"],
        "category_risk_score": data["category_risk_score"].round(6),
        "is_fraud": data["is_fraud"],
        "fraud_label": data["fraud_label"],
        "attack_phase": data["attack_phase"],
        "dataset_split": data["dataset_split"],
        "fraud_prob": data["fraud_prob"].round(6),
        "risk_tier": data["risk_tier"],
    })
    fact.to_csv(os.path.join(OUT_DIR, "fact_transactions.csv"), index=False)

    # small dimension / metric tables
    print("6/6  Building feature importance, threshold sweep and PR curve ...")
    gain = booster.feature_importance(importance_type="gain")
    imp = pd.DataFrame({"feature": booster.feature_name(), "gain": gain})
    imp["contribution_pct"] = (imp["gain"] / imp["gain"].sum() * 100).round(2)
    pretty = {
        "spend_last_24h": "24h spending velocity",
        "amt_to_avg_amt_ratio": "Personalised monetary shock",
        "category_risk_score": "Merchant category risk",
        "transactions_last_24h": "24h transaction count",
        "hour_of_day": "Hour of day",
        "user_age": "Cardholder age",
        "distance_from_home": "Distance from home",
    }
    imp["feature_label"] = imp["feature"].map(pretty).fillna(imp["feature"])
    imp.sort_values("contribution_pct", ascending=False).to_csv(
        os.path.join(OUT_DIR, "dim_feature_importance.csv"), index=False
    )

    y_true = y_test.to_numpy()
    amt_test = data.loc[test_idx, "amt"].to_numpy()
    rows = []
    for t in np.round(np.arange(0.01, 1.00, 0.01), 2):
        pred = y_prob >= t
        tp = int(((pred) & (y_true == 1)).sum())
        fp = int(((pred) & (y_true == 0)).sum())
        fn = int(((~pred) & (y_true == 1)).sum())
        tn = int(((~pred) & (y_true == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({
            "threshold": t,
            "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "true_negative": tn,
            "precision": round(prec, 4) if prec == prec else None,
            "recall": round(rec, 4) if rec == rec else None,
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec and rec else None,
            "false_positive_rate": round(fp / (fp + tn), 6),
            "amount_protected": round(float(amt_test[(pred) & (y_true == 1)].sum()), 2),
            "amount_lost": round(float(amt_test[(~pred) & (y_true == 1)].sum()), 2),
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "model_threshold_sweep.csv"), index=False)

    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    pd.DataFrame({
        "threshold": np.append(thr, 1.0).round(6),
        "precision": prec.round(6),
        "recall": rec.round(6),
    }).iloc[::max(1, len(prec) // 2000)].to_csv(
        os.path.join(OUT_DIR, "pr_curve.csv"), index=False
    )

    print("\nDone. Files written to ./tableau/:")
    for f in sorted(os.listdir(OUT_DIR)):
        size = os.path.getsize(os.path.join(OUT_DIR, f)) / 1e6
        print(f"  {f:<35} {size:8.1f} MB")

if __name__ == "__main__":
    main()
