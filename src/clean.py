"""Limpieza del dataset (paso previo al feature engineering)."""
from __future__ import annotations

import pandas as pd

ID_COL = "Booking_ID"
DATE_COLS = ["arrival_year", "arrival_month", "arrival_date"]


def _invalid_date_keys(df: pd.DataFrame) -> set[tuple[int, int, int]]:
    """Combinaciones (año, mes, día) que no forman una fecha válida."""
    invalid: set[tuple[int, int, int]] = set()
    combos = df[DATE_COLS].drop_duplicates()
    for row in combos.itertuples(index=False):
        y, m, d = int(row.arrival_year), int(row.arrival_month), int(row.arrival_date)
        try:
            pd.Timestamp(year=y, month=m, day=d)
        except (ValueError, OverflowError):
            invalid.add((y, m, d))
    return invalid


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Aplica el pipeline de limpieza acordado en Entrega 2.

    - Elimina Booking_ID
    - Elimina filas con fecha de llegada inválida
    - Conserva filas con precio 0 o sin huéspedes (se documentan, no se filtran)

    Returns
    -------
    df_clean, report : dict con conteos por paso
    """
    report: dict = {"filas_iniciales": len(df)}
    out = df.copy()

    out = out.drop(columns=[ID_COL], errors="ignore")
    report["dropped_booking_id"] = True

    invalid_keys = _invalid_date_keys(out)
    report["fechas_invalidas"] = sorted(invalid_keys)

    if invalid_keys:
        mask_invalid = out.apply(
            lambda r: (
                int(r.arrival_year),
                int(r.arrival_month),
                int(r.arrival_date),
            )
            in invalid_keys,
            axis=1,
        )
        report["filas_fecha_invalida"] = int(mask_invalid.sum())
        out = out.loc[~mask_invalid].copy()
    else:
        report["filas_fecha_invalida"] = 0

    report["filas_finales"] = len(out)
    report["filas_eliminadas"] = report["filas_iniciales"] - report["filas_finales"]

    # Chequeos de consistencia (solo reporte, sin filtrar)
    report["chequeos"] = {
        "cero_adultos_y_ninos": int(
            ((out["no_of_adults"] == 0) & (out["no_of_children"] == 0)).sum()
        ),
        "cero_noches": int(
            ((out["no_of_weekend_nights"] + out["no_of_week_nights"]) == 0).sum()
        ),
        "precio_cero": int((out["avg_price_per_room"] == 0).sum()),
        "precio_negativo": int((out["avg_price_per_room"] < 0).sum()),
        "lead_time_negativo": int((out["lead_time"] < 0).sum()),
    }

    return out, report
