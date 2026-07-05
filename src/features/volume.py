"""Volume-based features.

`rolling(20)` is trailing and inclusive of the current day — the average at
date t uses Volume[t-19..t], never anything after t.
"""

import pandas as pd

VOLUME_AVG_WINDOW = 20


def compute_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    volume = df["Volume"]
    avg_volume_20d = volume.rolling(VOLUME_AVG_WINDOW).mean()
    volume_ratio = volume / avg_volume_20d
    return pd.DataFrame(
        {"avg_volume_20d": avg_volume_20d, "volume_ratio": volume_ratio},
        index=df.index,
    )
