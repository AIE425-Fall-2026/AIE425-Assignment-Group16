import numpy as np


def metrics(actual, pred, mask=None):
    """Section 2 style: coverage in percent. mask=None -> every non-NaN prediction."""
    mask = ~np.isnan(pred) if mask is None else mask
    err = actual[mask] - pred[mask]
    return {"eligible": len(pred), "predicted": int(mask.sum()), "coverage_%": mask.mean() * 100,
            "MAE": np.abs(err).mean() if mask.any() else np.nan, "RMSE": np.sqrt((err ** 2).mean()) if mask.any() else np.nan}


def prediction_summary(actual, pred):
    """Section 3 style: coverage as a fraction (0-1). Returns MAE, RMSE, coverage, predictions, evaluated."""
    a = np.asarray(actual)
    p = np.asarray(pred)
    valid = np.isfinite(p)
    err = p[valid] - a[valid]
    return {"MAE": float(np.mean(np.abs(err))) if valid.any() else np.nan,
            "RMSE": float(np.sqrt(np.mean(err ** 2))) if valid.any() else np.nan,
            "coverage": float(valid.mean()) if len(valid) else 0.0,
            "predictions": int(valid.sum()), "evaluated": len(a)}
