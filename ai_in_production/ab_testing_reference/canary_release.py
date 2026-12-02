# Roll out gradually to catch issues early:
# Week 1: 1% traffic to new model
# Week 2: 5% (if metrics look good)
# Week 3: 20%
# Week 4: 50%
# Week 5: 100%

from traffic_splitting import get_model_variant
from model_serving import model_a, model_b

ROLLOUT_STAGES = [1, 5, 20, 50, 100]
current_stage = 0  # 1% traffic


def get_model(user_id):
    pct = ROLLOUT_STAGES[current_stage]
    return model_b if get_model_variant(user_id, "canary", pct) == "B" else model_a
