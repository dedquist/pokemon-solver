"""Serve a frozen Nolelle BC checkpoint using its own token IDs and v4 encoder."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "runs"
sys.path[:0] = [str(root/"vgc-bench-deps"), str(root/"external-nolelle/source/src")]
import numpy as np
import torch
from vgc.bc import encoding as enc
from vgc.bc.model import BcPolicyNet

torch.set_num_threads(1)
checkpoint = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
assert checkpoint["encoder_layout_version"] == enc.ENCODER_LAYOUT_VERSION == "bc-encoding-v4"
sizes = {}
for name in ("species", "ability", "move", "item", "target"):
    vocab = checkpoint[name+"_vocab"]
    setattr(enc, name.upper()+"_TO_IDX", {v:i for i,v in enumerate(vocab)})
    sizes[name+"_vocab_size"] = len(vocab)
model = BcPolicyNet(**sizes, heads=checkpoint["heads"])
model.load_state_dict(checkpoint["state_dict"], strict=True)
model.eval()
print("Ready: "+sys.argv[2],file=sys.stderr,flush=True)
for line in sys.stdin:
    batch = json.loads(line)
    rows = []
    for row in batch["rows"]:
        record = row["bc"]
        idx, scalar = enc.flatten_state(enc.encode_state(record))
        idx = np.tile(idx,(2,1))
        scalar = np.concatenate((np.tile(scalar,(2,1)),np.eye(2,dtype=np.float32)),axis=1)
        with torch.inference_mode():
            moves, targets, _ = model(torch.from_numpy(idx),torch.from_numpy(scalar))
            moves = moves.log_softmax(-1).tolist()
            targets = targets.log_softmax(-1).tolist()
        logits = [sum(moves[i][enc.MOVE_TO_IDX.get(m,enc.MOVE_TO_IDX["<unk>"])] +
                      targets[i][enc.TARGET_TO_IDX[t]] for i,(m,t) in enumerate(choice))
                  for choice in record["choices"]]
        rows.append({"logits":logits})
    print(json.dumps({"id":batch["id"],"rows":rows},allow_nan=False),flush=True)
