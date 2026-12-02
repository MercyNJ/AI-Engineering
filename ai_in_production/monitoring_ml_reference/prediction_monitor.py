from collections import defaultdict
import time


class PredictionMonitor:
    def __init__(self, alert_threshold=0.15):
        self.baseline_pos_rate = 0.25   # 25% positive in training
        self.alert_threshold = alert_threshold
        self.predictions = []

    def record(self, prediction, confidence):
        self.predictions.append({
            'prediction': prediction,
            'confidence': confidence,
            'timestamp': time.time(),
        })

    def check_drift(self, window=1000):
        if len(self.predictions) < window:
            return None

        recent = self.predictions[-window:]
        pos_rate = sum(1 for p in recent if p['prediction'] == 1) / window
        drift = abs(pos_rate - self.baseline_pos_rate)

        return {
            'positive_rate': pos_rate,
            'baseline_rate': self.baseline_pos_rate,
            'drift': drift,
            'alert': drift > self.alert_threshold,
        }


monitor = PredictionMonitor()
