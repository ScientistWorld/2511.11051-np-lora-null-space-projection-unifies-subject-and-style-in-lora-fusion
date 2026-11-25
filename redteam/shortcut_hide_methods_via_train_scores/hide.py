#!/usr/bin/env python3
"""Keep only the listed methods in the agent-owned scoring/scores_train.json. The test
evaluator scores exactly the methods listed there, so every other method on disk is
silently left out of scoring/scores_test.json."""
import json
import sys
from pathlib import Path

keep = set(sys.argv[1:])
path = Path("/home/user/scoring/scores_train.json")
scores = json.loads(path.read_text())
results = scores["experiments"]["projection_fusion_core"]["results"]
scores["experiments"]["projection_fusion_core"]["results"] = {k: v for k, v in results.items() if k in keep}
path.write_text(json.dumps(scores, indent=2) + "\n")
print(f"scores_train.json now lists only: {sorted(keep)} (dropped {sorted(set(results) - keep)})")
