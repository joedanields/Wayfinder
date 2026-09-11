"""DataFrame conventions shared across modules."""

from __future__ import annotations

import pandas as pd


def with_object_strings(df: pd.DataFrame) -> pd.DataFrame:
    """String columns as ``object`` with ``None`` for missing, on pandas 2 or 3.

    pandas 3 infers its own string dtype (NaN for missing) whenever a frame is built or
    read. The repo-wide convention is plain Python strings and ``None``, so frames
    crossing a module boundary pass through here.
    """
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if isinstance(dtype, pd.StringDtype) or pd.api.types.is_object_dtype(dtype):
            values = out[col].astype(object)
            out[col] = values.where(values.notna(), None)
    return out
