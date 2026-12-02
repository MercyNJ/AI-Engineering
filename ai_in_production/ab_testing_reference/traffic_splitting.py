import random
import hashlib


def get_model_variant(user_id, experiment_name, traffic_pct=10):
    """Consistent assignment — same user always gets same variant."""
    seed = f"{user_id}:{experiment_name}"
    hash_ = int(hashlib.md5(seed.encode()).hexdigest(), 16) % 100
    return "B" if hash_ < traffic_pct else "A"


if __name__ == "__main__":
    # Consistent split
    print(get_model_variant("user_123", "rec-experiment"))  # always same
    print(get_model_variant("user_456", "rec-experiment"))
