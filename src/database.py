from datetime import datetime
from pathlib import Path
import pandas as pd

LOG_FILE = Path("Data/simulation_logs.csv")


def log_simulation(payload: dict) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **payload}
    df_new = pd.DataFrame([row])
    if LOG_FILE.exists():
        df_old = pd.read_csv(LOG_FILE)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(LOG_FILE, index=False)


def load_simulation_logs() -> pd.DataFrame:
    if LOG_FILE.exists():
        return pd.read_csv(LOG_FILE)
    return pd.DataFrame(columns=["timestamp"])
