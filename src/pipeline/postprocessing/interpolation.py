import math

import numpy as np
import pandas as pd


def calculate_distance(pt1, pt2):
    return np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)


def interpolate_df(df, col_name: str, fill: bool = False):
    s = df[col_name]
    x = s.apply(lambda v: v[0] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)
    y = s.apply(lambda v: v[1] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)

    if fill:
        x = x.interpolate(method="linear").bfill().ffill()
        y = y.interpolate(method="linear").bfill().ffill()
    else:
        x = x.interpolate(method="linear", limit_area="inside")
        y = y.interpolate(method="linear", limit_area="inside")

    combined = pd.Series(
        [(xi, yi) if not (math.isnan(xi) and math.isnan(yi)) else np.nan for xi, yi in zip(x, y)],
        index=s.index,
    )
    df[col_name] = combined
    return df


def smooth_df(df, col_name: str):
    s = df[col_name]
    x = s.apply(lambda v: v[0] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)
    y = s.apply(lambda v: v[1] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan)

    x.iloc[::2] = np.nan
    y.iloc[::2] = np.nan
    x = x.interpolate(method="linear", limit_area="inside")
    y = y.interpolate(method="linear", limit_area="inside")

    combined = pd.Series(
        [(xi, yi) if not (math.isnan(xi) and math.isnan(yi)) else np.nan for xi, yi in zip(x, y)],
        index=s.index,
    )
    df[col_name] = combined
    return df
