"""Batched read-only inference on FP32 transport. No NumPy dependency."""
import base64
import json
from pathlib import Path
import runpy
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
elite = runpy.run_path(str(Path(__file__).resolve().parents[1]/'train-elite.py'))


def decode(row):
    raw = torch.frombuffer(bytearray(base64.b64decode(row['packed'], validate=True)), dtype=torch.float32)
    tokens = raw.reshape(-1, 26)
    n = row['stateLength']
    if not 0 < n < len(tokens) or len(tokens) > 4096:
        raise ValueError('Invalid token count')
    return tokens[:n], tokens[n:]


def tensors(rows):
    states, actions = zip(*(decode(row) for row in rows))
    def pad(batch):
        x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        cats = x[..., :8].long()
        return torch.stack((cats % 128, cats // 128), -1), x[..., 8:], cats[..., 0].ne(0)
    return (*pad(states), *pad(actions)), [len(x) for x in actions]


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['schema'] != elite['SCHEMA']:
        raise ValueError('Unexpected observation version')
    if ck['modelVersion'] == elite['CTS_VERSION']:
        model = elite['CtsPolicy']()
    elif ck['modelVersion'] == elite['MODEL']:
        model = elite['EliteNet'](**ck['modelConfig'])
    else:
        raise ValueError('Unknown frozen model version')
    model.load_state_dict(ck['model'], strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def main():
    device = sys.argv[sys.argv.index('--device') + 1]
    limit = int(sys.argv[sys.argv.index('--batch') + 1])
    torch.set_num_threads(1)
    model = load_model(sys.argv[2], device)
    for line in sys.stdin:
        data = json.loads(line)
        if not 0 < len(data['rows']) <= limit or data['schema'] != elite['SCHEMA']:
            raise ValueError('Unexpected batch')
        inputs, lengths = tensors(data['rows'])
        v, logits = model(*(x.to(device) for x in inputs))
        rows = [dict(value=y, logits=p[:n]) for y, p, n in zip(v.sigmoid().tolist(), logits.tolist(), lengths)]
        print(json.dumps(dict(id=data['id'], rows=rows), allow_nan=False, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main()
