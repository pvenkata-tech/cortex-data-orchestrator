"""
Anomaly Detection Tool — Isolation Forest over sensor time-series.

Scikit-learn's Isolation Forest is an unsupervised algorithm that identifies
anomalous readings by measuring how quickly a data point can be "isolated" in
a random forest of decision trees.  Points that are easy to isolate (require
few splits) are flagged as anomalies.

The agent calls this tool when the user asks about "spikes", "unusual readings",
or "anomalies" in sensor data for a given machine or time window.

Output:
  - Top anomalous timestamps with their sensor values and anomaly scores.
  - Statistical context (mean, std, threshold used).
  - A plain-English summary suitable for inclusion in an RCA report.
"""

from typing import Any

import duckdb
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config.settings import GOLD_INCIDENTS

_GOLD_PARQUET = GOLD_INCIDENTS / "part-00000.parquet"


def _load_sensor_data(
    machine_id: str | None = None,
    sensor: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    if not _GOLD_PARQUET.exists():
        raise FileNotFoundError(
            f"Gold table not found at {_GOLD_PARQUET}. Run the pipeline first."
        )

    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW manufacturing_incidents AS SELECT * FROM read_parquet('{_GOLD_PARQUET}')"
    )

    conditions = ["sensor_value IS NOT NULL"]
    if machine_id:
        conditions.append(f"machine_id = '{machine_id}'")
    if sensor:
        conditions.append(f"sensor = '{sensor}'")
    if start_date:
        conditions.append(f"date >= '{start_date}'")
    if end_date:
        conditions.append(f"date <= '{end_date}'")

    where = " AND ".join(conditions)
    sql = f"""
        SELECT timestamp, date, machine_id, line, sensor, sensor_value
        FROM manufacturing_incidents
        WHERE {where}
        ORDER BY machine_id, sensor, timestamp
    """
    return con.execute(sql).df()


def _run_isolation_forest(df: pd.DataFrame, contamination: float = 0.08) -> pd.DataFrame:
    """
    Run Isolation Forest per (machine_id, sensor) group.
    Adds columns: anomaly_score, is_anomaly.
    """
    if df.empty:
        return df.assign(anomaly_score=pd.Series(dtype=float), is_anomaly=pd.Series(dtype=bool))

    result_frames = []

    for (machine, sens), group in df.groupby(["machine_id", "sensor"]):
        if len(group) < 4:
            group = group.copy()
            group["anomaly_score"] = 0.0
            group["is_anomaly"] = False
            result_frames.append(group)
            continue

        values = group[["sensor_value"]].values
        scaler = StandardScaler()
        scaled = scaler.fit_transform(values)

        clf = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
        )
        clf.fit(scaled)

        scores = clf.score_samples(scaled)          # more negative = more anomalous
        labels = clf.predict(scaled)                # -1 = anomaly, 1 = normal

        group = group.copy()
        group["anomaly_score"] = np.round(-scores, 4)  # flip sign: higher = more anomalous
        group["is_anomaly"] = labels == -1
        result_frames.append(group)

    if not result_frames:
        return df

    return pd.concat(result_frames, ignore_index=True)


@tool
def detect_anomalies(
    machine_id: str = "",
    sensor: str = "",
    start_date: str = "",
    end_date: str = "",
) -> str:
    """
    Run Isolation Forest anomaly detection on sensor data for a given machine
    and/or sensor within an optional date range.

    Use this tool when the user asks about sensor spikes, unusual readings,
    predictive maintenance alerts, or wants to know if a machine was behaving
    abnormally during a specific period.

    Args:
        machine_id:  Machine identifier, e.g. "MDU-A01".  Empty string = all machines.
        sensor:      Sensor name, e.g. "temperature_C".  Empty string = all sensors.
        start_date:  ISO date string YYYY-MM-DD (inclusive).  Empty = no lower bound.
        end_date:    ISO date string YYYY-MM-DD (inclusive).  Empty = no upper bound.

    Returns:
        Plain-text anomaly report with top anomalous readings and statistics.
    """
    try:
        df = _load_sensor_data(
            machine_id=machine_id or None,
            sensor=sensor or None,
            start_date=start_date or None,
            end_date=end_date or None,
        )

        if df.empty:
            return (
                f"No sensor data found for the given parameters "
                f"(machine={machine_id or 'any'}, sensor={sensor or 'any'}, "
                f"dates={start_date or '?'} – {end_date or '?'})."
            )

        enriched = _run_isolation_forest(df)
        anomalies = enriched[enriched["is_anomaly"]].sort_values("anomaly_score", ascending=False)

        lines = []
        total_readings = len(enriched)
        total_anomalies = int(anomalies["is_anomaly"].sum())

        lines.append(
            f"Anomaly Detection Results  |  {total_anomalies} anomalies "
            f"detected out of {total_readings} readings ({total_anomalies/total_readings*100:.1f}%)"
        )
        lines.append(
            f"Parameters: machine={machine_id or 'all'}, sensor={sensor or 'all'}, "
            f"dates={start_date or 'all'} – {end_date or 'all'}"
        )
        lines.append("")

        if anomalies.empty:
            lines.append("No anomalies detected — all readings within normal operating range.")
        else:
            lines.append("Top anomalous readings:")
            top = anomalies.head(10)[
                ["timestamp", "machine_id", "sensor", "sensor_value", "anomaly_score"]
            ]
            lines.append(top.to_string(index=False))

            # Per-sensor statistics
            lines.append("\nStatistics by machine / sensor:")
            for (m, s), grp in enriched.groupby(["machine_id", "sensor"]):
                a_count = int(grp["is_anomaly"].sum())
                if a_count > 0:
                    mean_val = grp["sensor_value"].mean()
                    std_val = grp["sensor_value"].std()
                    max_anom = grp.loc[grp["is_anomaly"], "sensor_value"].max()
                    lines.append(
                        f"  {m} | {s}: {a_count} anomalies, "
                        f"mean={mean_val:.2f}, std={std_val:.2f}, "
                        f"max_anomalous_value={max_anom:.2f}"
                    )

        return "\n".join(lines)

    except Exception as e:
        return f"Anomaly detection error: {type(e).__name__}: {e}"
