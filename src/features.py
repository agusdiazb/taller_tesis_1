"""Feature engineering para modelado."""
from __future__ import annotations

import pandas as pd

from .config import HIGH_LEADTIME_THRESHOLD, HIGH_SEASON_MONTHS, LEAD_TIME_BINS, LEAD_TIME_LABELS

# Variables de historial que se reemplazan por derivadas (multicolinealidad, EDA §17)
HISTORY_COLS_TO_DROP = [
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
]

# Redundantes con total_nights (decisión documentada en FEATURES.md)
NIGHT_COLS_TO_DROP = ["no_of_weekend_nights", "no_of_week_nights"]

# Temporales crudas reemplazadas por is_high_season
ARRIVAL_COLS_TO_DROP = ["arrival_year", "arrival_month", "arrival_date"]

# Identificador / target
NON_FEATURE_COLS = ["Booking_ID", "booking_status", "y"]

# Derivadas numéricas creadas en este módulo
# Nota: has_special_requests se crea pero NO entra al modelo (redundante con no_of_special_requests)
ENGINEERED_NUMERIC = [
    "total_nights",
    "total_guests",
    "is_family",
    "is_high_season",
    "is_arrival_weekend",
    "price_per_guest",
    "has_history",
    "previous_cancellation_ratio",
    "is_online_high_leadtime",   # interacción clave para Regresión Logística
]

ENGINEERED_CATEGORICAL = ["lead_time_bin", "stay_type"]

# Numéricas originales que permanecen para el modelo
BASE_NUMERIC = [
    "no_of_adults",
    "no_of_children",
    "lead_time",
    "avg_price_per_room",
    "no_of_special_requests",
    "required_car_parking_space",
]

BASE_CATEGORICAL = [
    "type_of_meal_plan",
    "room_type_reserved",
    "market_segment_type",
]


def build_target(df: pd.DataFrame, target_col: str = "booking_status") -> pd.DataFrame:
    """Binariza la variable objetivo: 1 = Canceled, 0 = Not_Canceled."""
    out = df.copy()
    out["y"] = (out[target_col] == "Canceled").astype(int)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea variables derivadas alineadas al EDA y a la Entrega 2.

    Fórmulas
    --------
    total_nights : weekend_nights + week_nights
    total_guests : adults + children
    has_special_requests : 1 si no_of_special_requests > 0
    is_family : 1 si no_of_children > 0
    is_high_season : 1 si mes en {6, 7, 8, 12}
    is_arrival_weekend : 1 si la llegada cae viernes/sábado
    price_per_guest : avg_price_per_room / max(total_guests, 1)
    has_history : 1 si hubo reservas o cancelaciones previas
    previous_cancellation_ratio : cancel_prev / (cancel_prev + ok_prev); 0 si sin historial
    lead_time_bin : discretización en 6 intervalos
    stay_type : bin de total_nights (1 / 2-3 / 4+)
    """
    out = df.copy()

    out["total_nights"] = out["no_of_weekend_nights"] + out["no_of_week_nights"]
    out["total_guests"] = out["no_of_adults"] + out["no_of_children"]
    out["has_special_requests"] = (out["no_of_special_requests"] > 0).astype(int)  # solo FE, no entra al modelo
    out["is_family"] = (out["no_of_children"] > 0).astype(int)
    out["is_high_season"] = out["arrival_month"].isin(HIGH_SEASON_MONTHS).astype(int)
    arrival_date_full = pd.to_datetime(
        dict(
            year=out["arrival_year"].astype(int),
            month=out["arrival_month"].astype(int),
            day=out["arrival_date"].astype(int),
        ),
        errors="coerce",
    )
    # viernes(4) y sábado(5): llegadas asociadas a ocio/escapadas
    out["is_arrival_weekend"] = arrival_date_full.dt.dayofweek.isin([4, 5]).astype(int)
    out["price_per_guest"] = out["avg_price_per_room"] / out["total_guests"].clip(lower=1)

    # Interacción explícita para LR: Online + alta antelación = riesgo extremo (EDA §18)
    out["is_online_high_leadtime"] = (
        (out["market_segment_type"] == "Online") & (out["lead_time"] > HIGH_LEADTIME_THRESHOLD)
    ).astype(int)

    prev_cancel = out["no_of_previous_cancellations"]
    prev_ok = out["no_of_previous_bookings_not_canceled"]
    out["has_history"] = ((prev_cancel + prev_ok) > 0).astype(int)

    denom = prev_cancel + prev_ok
    out["previous_cancellation_ratio"] = 0.0
    mask_hist = denom > 0
    out.loc[mask_hist, "previous_cancellation_ratio"] = (
        prev_cancel[mask_hist] / denom[mask_hist]
    ).astype(float)

    max_lt = int(out["lead_time"].max())
    bins = LEAD_TIME_BINS.copy()
    if bins[-1] <= max_lt:
        bins[-1] = max_lt + 1
    out["lead_time_bin"] = pd.cut(
        out["lead_time"],
        bins=bins,
        labels=LEAD_TIME_LABELS,
        include_lowest=True,
    )
    out["stay_type"] = pd.cut(
        out["total_nights"],
        bins=[-1, 1, 3, 999],
        labels=["1_night", "2_3_nights", "4plus_nights"],
        include_lowest=True,
    )

    return out


def columns_dropped_for_modeling() -> list[str]:
    """Columnas que no deben entrar al modelo (solo para documentación / validación)."""
    return (
        NON_FEATURE_COLS
        + HISTORY_COLS_TO_DROP
        + NIGHT_COLS_TO_DROP
        + ARRIVAL_COLS_TO_DROP
    )


def get_modeling_column_lists() -> dict[str, list[str]]:
    """
    Listas de columnas para la etapa de encoding (paso 2).

    Nota: lead_time (continua) y lead_time_bin (categórica) coexisten;
    los árboles pueden usar ambas; para LR conviene evaluar solo lead_time.
    """
    return {
        "numeric": BASE_NUMERIC + ENGINEERED_NUMERIC,
        "categorical": BASE_CATEGORICAL + ENGINEERED_CATEGORICAL,
        "target": ["y"],
        "dropped": [c for c in columns_dropped_for_modeling() if c not in ("y", "Booking_ID")],
    }


def validate_engineered_features(df: pd.DataFrame) -> dict:
    """Chequeos rápidos post-FE para el informe."""
    checks = {
        "ratio_en_rango_0_1": bool(
            df["previous_cancellation_ratio"].between(0, 1).all()
        ),
        "ratio_cero_sin_historial": bool(
            (df.loc[df["has_history"] == 0, "previous_cancellation_ratio"] == 0).all()
        ),
        "pct_con_historial": round(df["has_history"].mean() * 100, 2),
        "tasa_cancel_sin_historial": round(
            df.loc[df["has_history"] == 0, "y"].mean() * 100, 2
        ),
        "tasa_cancel_con_historial": round(
            df.loc[df["has_history"] == 1, "y"].mean() * 100, 2
        ),
        "lead_time_bin_nulos": int(df["lead_time_bin"].isna().sum()),
        "stay_type_nulos": int(df["stay_type"].isna().sum()),
        "price_per_guest_negativo": int((df["price_per_guest"] < 0).sum()),
    }
    return checks
