import json
import logging
import time

from prediction_monitor import monitor  # PredictionMonitor instance from prediction_monitor.py

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def predict_and_log(model, features, request_id):
    start = time.time()
    prediction = model.predict([features])[0]
    latency = (time.time() - start) * 1000

    logger.info(json.dumps({
        'request_id': request_id,
        'prediction': int(prediction),
        'latency_ms': round(latency, 2),
        'features': features.tolist(),   # features must be a numpy array
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ'),
    }))

    monitor.record(prediction, confidence=0.85)
    return prediction
