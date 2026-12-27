"""Scores of a set of predictions."""

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def scores(predictions, settings):
    """Return the errors in kelvin, and the error the inner folds expected."""
    truth, guess = predictions["measured"], predictions["predicted"]
    return {
        "tested": len(predictions),
        "r2": round(r2_score(truth, guess), 3),
        "rmse_K": round(root_mean_squared_error(truth, guess), 2),
        "mae_K": round(mean_absolute_error(truth, guess), 2),
        "inner_rmse_K": round(float(settings["inner_rmse"].mean()), 2),
    }
