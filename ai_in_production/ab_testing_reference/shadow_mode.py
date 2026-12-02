# Shadow mode: the new model receives all requests and makes predictions,
# but those predictions are NOT shown to users. Compare outputs offline.

from model_serving import model_a, model_b


def log_shadow(production, shadow):
    """Stand-in: replace with real logging."""
    print(f"production={production} shadow={shadow}")


def log_error(message):
    """Stand-in: replace with real logging."""
    print(message)


def predict_with_shadow(features):
    # Production prediction (user sees this)
    prod_pred = model_a.predict([features])[0]

    # Shadow prediction (logged but NOT used)
    try:
        shadow_pred = model_b.predict([features])[0]
        log_shadow(production=prod_pred, shadow=shadow_pred)
    except Exception as e:
        log_error(f"Shadow model failed: {e}")
    # Production prediction is unaffected even if shadow fails

    return prod_pred
