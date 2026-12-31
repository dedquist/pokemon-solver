"""Fit the experimental Showdown observation model using PyTorch."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import sys
from pathlib import Path
import tempfile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from elite_upgrade import EliteUpgrade, MODEL as UPGRADE, train_upgrade
from cts_ppo import CtsPolicy, CTS_VERSION


SCHEMA = "reg-md-relational/1"
MODEL = "factorized-attention/1"
BUCKETS, FIELDS, SCALARS = 32768, 8, 18


class AttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x, mask):
        batch, length, width = x.shape
        # Explicit operations also work with backends that lack fused SDPA.
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        def heads(tensor):
            return tensor.reshape(batch, length, 4, width // 4).transpose(1, 2)
        q, k, v = map(heads, (q, k, v))
        scores = q @ k.transpose(-1, -2) * ((width // 4) ** -0.5)
        attention = scores.masked_fill(~mask[:, None, None, :], -10000).softmax(dim=-1)
        attended = (attention @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(attended)
        return x + self.ff(x)


class EliteNet(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.categories_low = nn.Embedding(128, width, padding_idx=0)
        self.categories_high = nn.Embedding(256, width, padding_idx=0)
        self.field_multipliers = nn.Parameter(torch.ones(FIELDS, width))
        self.numbers = nn.Linear(SCALARS, width)
        self.encoder = nn.ModuleList(AttentionBlock(width) for _ in range(layers))
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.policy = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, 1))
        self.context = nn.Linear(width, width)

    def embed(self, cats, nums):
        low = self.categories_low(cats[..., 0])
        high = self.categories_high(cats[..., 1])
        return ((low + high) * self.field_multipliers).sum(dim=-2) + self.numbers(nums)

    def forward(self, state_cat, state_num, state_mask, action_cat, action_num, action_mask):
        state = self.embed(state_cat, state_num)
        for block in self.encoder:
            state = block(state, state_mask)
        context = state[:, 0]
        actions = self.embed(action_cat, action_num)
        logits = self.policy(actions + self.context(context)[:, None, :]).squeeze(-1)
        return self.value(context).squeeze(-1), logits.masked_fill(~action_mask, -10000)


def encode_row(row):
    def tensors(name):
        cats = torch.tensor([token["cat"] for token in row[name]], dtype=torch.long)
        nums = torch.tensor([token["num"] for token in row[name]], dtype=torch.float32)
        if cats.ndim != 2 or cats.size(1) != FIELDS or nums.shape != (cats.size(0), SCALARS):
            raise ValueError(f"Bad {name} token shape")
        return torch.stack((cats % 128, cats // 128), dim=-1), nums
    return (*tensors("state"), *tensors("actions"))



def load_rows(path, with_behavior=False, decision_advantage=False, stable_control=False,
              soft_pairs=False, preference_pairs=False):
    with path.open(encoding="utf-8-sig") as file:
        metadata = json.loads(next(file))
        if (metadata.get("schema"), metadata.get("buckets"), metadata.get("tokenFields"),
                metadata.get("scalars")) != (SCHEMA, BUCKETS, FIELDS, SCALARS):
            raise ValueError(f"{path}: incompatible observation schema")
        groups = {}
        splits = {"train": [], "validation": []}
        for line in file:
            row = json.loads(line)
            split = row["split"]
            if groups.setdefault(row["pair"], split) != split:
                raise ValueError(f"{path}: match pair leaked across splits")
            if not row["state"] or not 0 <= row["selected"] < len(row["actions"]) or row["y"] not in (0, 0.5, 1):
                raise ValueError(f"{path}: invalid value or policy target")
            encoded = (*encode_row(row), row["y"], row["selected"])
            if with_behavior:
                behavior = row.get("behavior", {})
                baseline = behavior.get("baseline", math.nan)
                log_prob = behavior.get("logProbability", math.nan)
                if not 0 <= baseline <= 1 or not math.isfinite(log_prob) or log_prob > 0 or not behavior.get("protocol"):
                    raise ValueError(f"{path}: missing frozen behavior data")
                weight = row["y"] - baseline
                if stable_control:
                    weight = math.exp(weight / 0.5)
                if decision_advantage or soft_pairs or preference_pairs:
                    comparison = row.get("comparison", {})
                    means = comparison.get("means", [])
                    indices = comparison.get("indices", [])
                    if (metadata.get("decisionComparisons") != 1 or len(means) != len(indices)
                            or len(means) < 2 or len(set(indices)) != len(indices)
                            or row["selected"] not in indices
                            or any(not 0 <= i < len(row["actions"]) for i in indices)
                            or any(not 0 <= value <= 1 for value in means)):
                        raise ValueError(f"{path}: invalid decision comparison")
                    if preference_pairs:
                        trials = comparison["trials"]
                        keys = [(trial["replyIndex"], trial["seed"]) for trial in trials[0]]
                        if len(trials) != len(indices) or len(keys) < 8 or any(
                                [(t["replyIndex"], t["seed"]) for t in group] != keys or
                                any(t["kind"] != "terminal" or t["score"] not in (0, 0.5, 1) for t in group)
                                for group in trials):
                            raise ValueError(f"{path}: preferences require matched terminal trials")
                        better, worse, confidence = [], [], []
                        for i, group in enumerate(trials):
                            for j in range(i):
                                gaps = [a["score"] - b["score"] for a, b in zip(group, trials[j])]
                                gap = sum(gaps) / len(gaps)
                                error = math.sqrt(sum((value - gap) ** 2 for value in gaps) /
                                                  (len(gaps) * (len(gaps) - 1)))
                                if abs(gap) <= max(0.05, error):
                                    continue
                                winner, loser = (i, j) if gap > 0 else (j, i)
                                better.append(indices[winner])
                                worse.append(indices[loser])
                                confidence.append(min(1.0, abs(gap) - error))
                        weight = (better or [0], worse or [0], confidence or [0.0])
                    elif soft_pairs:
                        scaled = [math.exp((value - max(means)) / 0.25) for value in means]
                        mass = sum(scaled)
                        weight = (indices, [value / mass for value in scaled])
                    else:
                        weight = means[indices.index(row["selected"])] - sum(means) / len(means)
                encoded = (*encoded, weight)
            splits[split].append(encoded)
    if not all(splits.values()):
        raise ValueError("Both training and validation need complete matches")
    return metadata, splits


def collate(rows):
    def padded(columns):
        cats, nums = columns
        cat = nn.utils.rnn.pad_sequence(cats, batch_first=True)
        num = nn.utils.rnn.pad_sequence(nums, batch_first=True)
        return cat, num, cat[:, :, 0].ne(0).any(dim=-1)
    state_cat, state_num, action_cat, action_num, labels, selected = zip(*rows)
    return (*padded((state_cat, state_num)), *padded((action_cat, action_num)),
            torch.tensor(labels, dtype=torch.float32), torch.tensor(selected, dtype=torch.long))


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu"), "CPU"
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name()
    if requested in ("auto", "directml"):
        try:
            import torch_directml
            if torch_directml.device_count():
                return torch_directml.device(), torch_directml.device_name(torch_directml.default_device()).rstrip("\0")
        except ImportError:
            if requested == "directml":
                raise RuntimeError("Install torch-directml in this Python environment") from None
    if requested != "auto":
        raise RuntimeError(f"No {requested} device available")
    return torch.device("cpu"), "CPU"


class DirectMLAdamW(torch.optim.Optimizer):
    """AdamW with primitive tensor operations supported by DirectML."""
    def __init__(self, parameters, lr):
        super().__init__(parameters, {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            rate = group["lr"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["step"] = torch.zeros(())
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"].add_(1)
                step = int(state["step"].item())
                mean, sq_mean = state["exp_avg"], state["exp_avg_sq"]
                mean.mul_(beta1).add_(grad, alpha=1 - beta1)
                sq_mean.mul_(beta2).add_(grad.square(), alpha=1 - beta2)
                denom = sq_mean.sqrt().div_(max(1e-12, 1 - beta2 ** step) ** 0.5).add_(group["eps"])
                param.mul_(1 - rate * group["weight_decay"])
                param.add_(mean / denom, alpha=-rate / (1 - beta1 ** step))


def cpu_payload(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_payload(item) for item in value]
    return value



def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(cpu_payload(payload), temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def epoch_pass(model, loader, device, optimizer=None, amp=False, reinforce=False, advantage=False,
               anchor=None, kl_weight=0, soft_pairs=False, value_only=False, preference_pairs=False):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(4, device=device)
    count = 0
    kl_sum = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    started = perf_counter()
    for data in loader:
        if preference_pairs:
            better, worse, confidence = (tensor.to(device) for tensor in data[-3:])
            data = data[:-3]
        elif soft_pairs:
            action_indices, target_probs = (tensor.to(device) for tensor in data[-2:])
            data = data[:-2]
        elif advantage:
            weights = data[-1].to(device)
            data = data[:-1]
        *inputs, y, selected = (tensor.to(device, non_blocking=device.type == "cuda") for tensor in data)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp else nullcontext():
                value, policy = model(*inputs)
            # Float32 losses keep extreme probabilities and masks stable.
            value, policy = value.float(), policy.float()
            if anchor is not None:
                with torch.no_grad():
                    _, reference_policy = anchor(*inputs)
            if device.type == "privateuseone":
                # DirectML 2.4.1 falls back on log_sigmoid; keep this equivalent softplus on-device.
                value_loss = (torch.logsumexp(torch.stack((torch.zeros_like(value), value)), dim=0) - y * value).mean()
            else:
                value_loss = F.binary_cross_entropy_with_logits(value, y)
            if preference_pairs:
                delta = policy.gather(1, better) - policy.gather(1, worse)
                reference_delta = reference_policy.gather(1, better) - reference_policy.gather(1, worse)
                policy_loss = (confidence * F.softplus(reference_delta - delta)).sum() / confidence.sum().clamp_min(1)
            elif value_only:
                policy_loss = value.new_zeros(())
            elif soft_pairs:
                selected_log_probs = policy.log_softmax(dim=1).gather(1, action_indices)
                policy_loss = -(target_probs * selected_log_probs).sum(dim=1).mean()
            elif advantage:
                policy_loss = (weights * F.cross_entropy(policy, selected, reduction="none")).mean()
            elif reinforce:
                weights = 0.2 + 0.8 * y
                policy_loss = (weights * F.cross_entropy(policy, selected, reduction="none")).mean()
            else:
                policy_loss = F.cross_entropy(policy, selected)
            if anchor is not None:
                safe_policy = policy.masked_fill(~inputs[-1], -1e9) if device.type != "privateuseone" else policy
                kl = F.kl_div(safe_policy.log_softmax(dim=1), reference_policy.float().softmax(dim=1),
                              reduction="batchmean")
                kl_sum += kl.detach() * len(y)
                policy_loss = policy_loss + kl_weight * kl
                with torch.no_grad():
                    log_probs = safe_policy.log_softmax(dim=1)
                    entropy_sum -= (log_probs.exp() * log_probs).sum()
            loss = value_loss + 0.25 * policy_loss
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
                optimizer.step()
        with torch.no_grad():
            totals += torch.stack((value_loss * len(y), policy_loss * len(y),
                                  (value.sigmoid() - y).square().sum(), (policy.argmax(1) == selected).float().sum()))
        count += len(y)
    result = (totals / count).tolist()  # Synchronizes the device once per partition.
    seconds = perf_counter() - started
    if not all(abs(value) < float("inf") for value in result):
        raise RuntimeError("Training produced a non-finite metric")
    metrics = dict(zip(("logLoss", "policyLoss", "brier", "policyAccuracy"), result),
                   positions=count, seconds=seconds, positionsPerSecond=count / seconds)
    if anchor is not None:
        metrics.update(anchorKL=float(kl_sum / count), anchorWeight=kl_weight,
                       policyEntropy=float(entropy_sum / count))
    return metrics


def train(args):
    # A running collector can hand performance settings to its future trainer.
    performance_path = args.output.parent / "training-performance.json"
    if args.cts and not args.resume and performance_path.is_file():
        performance = json.loads(performance_path.read_bytes())
        for key in ("batch", "epochs", "cpu_threads"):
            value = performance[key]
            if type(value) is not int or value < 1:
                raise ValueError(f"Invalid CTS performance setting: {key}")
            setattr(args, key, value)
    device, name = select_device(args.device)
    use_cuda = device.type == "cuda"
    amp = use_cuda and torch.cuda.is_bf16_supported() and not args.fp32
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    if use_cuda and not args.fp32:
        torch.set_float32_matmul_precision("high")
    with args.data.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    distill = args.teacher_ce or args.teacher_value_only
    stable = args.stable_control or args.soft_pairs or args.preference_pairs or distill
    advantage = args.advantage or args.decision_advantage or args.stable_control or args.soft_pairs or args.preference_pairs
    metadata, rows = load_rows(args.data, advantage, args.decision_advantage, args.stable_control, args.soft_pairs,
                               args.preference_pairs)
    if args.preference_pairs:
        coverage = {split: sum(any(row[-1][2]) for row in partition) for split, partition in rows.items()}
        print(json.dumps({"preferencePositions": coverage}), flush=True)
        if not coverage["train"]:
            raise ValueError("No informative terminal preferences in the training split")
    if advantage and (not metadata.get("selfPlay") or metadata.get("behaviorTemperature") != 1):
        raise ValueError("This advantage comparison requires self-play collected at temperature 1")
    if advantage:
        rows["validation"] = [row[:-1] for row in rows["validation"]]

    def collate_train(batch):
        if not advantage:
            return collate(batch)
        if args.preference_pairs:
            columns = zip(*(row[-1] for row in batch))
            padded = [nn.utils.rnn.pad_sequence([torch.tensor(values, dtype=dtype) for values in column], batch_first=True)
                      for column, dtype in zip(columns, (torch.long, torch.long, torch.float32))]
            return (*collate([row[:-1] for row in batch]), *padded)
        if args.soft_pairs:
            indices, probabilities = zip(*(row[-1] for row in batch))
            pad = nn.utils.rnn.pad_sequence
            return (*collate([row[:-1] for row in batch]),
                    pad([torch.tensor(values, dtype=torch.long) for values in indices], batch_first=True),
                    pad([torch.tensor(values, dtype=torch.float32) for values in probabilities], batch_first=True))
        return (*collate([row[:-1] for row in batch]), torch.tensor([row[-1] for row in batch], dtype=torch.float32))
    config = {} if args.cts else {"width": args.width, "layers": args.layers}
    model_version = CTS_VERSION if args.cts else MODEL
    hparams = {"batch": args.batch, "lr": args.lr, "seed": args.seed}
    if advantage:
        hparams["policyObjective"] = ("paired-decision-advantage" if args.decision_advantage
                                      else "frozen-monte-carlo-advantage")
    if stable:
        hparams["policyObjective"] = "soft-terminal-pairs" if args.soft_pairs else "positive-match-advantage"
    if args.preference_pairs:
        hparams["policyObjective"] = "confidence-weighted-terminal-preferences"
    if distill:
        if metadata.get("teacherTargets") != "openvgc:61000":
            raise ValueError("Expected verified openVGCengine teacher dataset")
        hparams["policyObjective"] = "teacher-legal-action" if args.teacher_ce else "teacher-matches-value-only"
    model = (CtsPolicy() if args.cts else EliteNet(**config)).to(device)
    anchor = None
    if args.anchor:
        with args.anchor.open("rb") as file:
            hparams.update(anchor=hashlib.file_digest(file, "sha256").hexdigest(),
                           anchorWeight=args.anchor_weight, anchorEpochs=args.anchor_epochs)
        reference = torch.load(args.anchor, map_location="cpu", weights_only=True)
        if (reference["schema"], reference.get("modelVersion"), reference.get("modelConfig", {})) != (SCHEMA, model_version, config):
            raise ValueError("Incompatible KL anchor checkpoint")
        anchor = (CtsPolicy() if args.cts else EliteNet(**config)).to(device).eval().requires_grad_(False)
        anchor.load_state_dict(reference["model"])
    optimizer = (DirectMLAdamW(model.parameters(), args.lr) if device.type == "privateuseone"
                 else torch.optim.AdamW(model.parameters(), lr=args.lr, fused=use_cuda, foreach=False))
    first = 0
    if args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
        if (initial["schema"], initial.get("modelVersion"), initial.get("modelConfig", {})) != (SCHEMA, model_version, config):
            raise ValueError("Incompatible bootstrap checkpoint")
        model.load_state_dict(initial["model"])
    if args.resume:
        checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
        if (checkpoint["dataHash"], checkpoint["modelConfig"], checkpoint["hparams"]) != (digest, config, hparams):
            raise ValueError("Checkpoint, dataset or training settings differ")
        if (checkpoint["schema"], checkpoint.get("modelVersion")) != (SCHEMA, model_version):
            raise ValueError("Incompatible checkpoint model or observation schema")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Backend-specific optimizer choices belong to this process.
        for group in optimizer.param_groups:
            group.update(fused=use_cuda, foreach=False)
        first = checkpoint["epoch"]
    validation = DataLoader(rows["validation"], batch_size=args.batch, collate_fn=collate, pin_memory=use_cuda)
    print(json.dumps({"device": str(device), "name": name, "amp": "bf16" if amp else "fp32",
                      "epochs": args.epochs, "cpuThreads": args.cpu_threads,
                      "torch": torch.__version__, "data": metadata, **config, **hparams}), flush=True)
    for epoch in range(first, first + args.epochs):
        shuffle = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(rows["train"]), generator=shuffle).tolist()
        # Keep preview batches separate: their menus can have 360 entries.
        order.sort(key=lambda i: rows["train"][i][2].shape[0] > 128)
        batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        shuffled_batches = [batches[i] for i in torch.randperm(len(batches), generator=shuffle).tolist()]
        train_loader = DataLoader(rows["train"], batch_sampler=shuffled_batches, collate_fn=collate_train,
                                  pin_memory=use_cuda)
        weight = args.anchor_weight * max(0, 1 - epoch / args.anchor_epochs) if anchor is not None else 0
        result = {"epoch": epoch + 1,
                  "train": epoch_pass(model, train_loader, device, optimizer, amp,
                                      metadata.get("selfPlay", False) and not distill,
                                      advantage, anchor, weight, args.soft_pairs, args.teacher_value_only, args.preference_pairs),
                  "validation": epoch_pass(model, validation, device, amp=amp, anchor=anchor if stable else None)}
        checkpoint = {"schema": SCHEMA, "epoch": epoch + 1, "dataHash": digest,
                      "modelVersion": model_version, "modelConfig": config, "hparams": hparams,
                      "model": model.state_dict(), "optimizer": optimizer.state_dict(), "metrics": result}
        save_checkpoint(args.output, checkpoint)
        if stable:
            save_checkpoint(args.output.with_stem(f"{args.output.stem}-epoch-{epoch + 1}"), checkpoint)
        print(json.dumps(result), flush=True)


@torch.inference_mode()
def score_stream(args):
    device, name = select_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
    version = checkpoint.get("modelVersion")
    if checkpoint["schema"] != SCHEMA or version not in (MODEL, UPGRADE, CTS_VERSION):
        raise ValueError("Incompatible checkpoint model or observation schema")
    model = CtsPolicy() if version == CTS_VERSION else EliteNet(**checkpoint["modelConfig"])
    if version == UPGRADE:
        model = EliteUpgrade(model, checkpoint["modelConfig"]["width"])
    model = model.to(device).eval()
    model.load_state_dict(checkpoint["model"])
    print(f"Loaded epoch {checkpoint['epoch']} on {name}", file=sys.stderr, flush=True)
    for line in sys.stdin:
        batch = json.loads(line)
        rows = batch["rows"]
        if batch.get("schema") != SCHEMA or not 1 <= len(rows) <= args.batch:
            raise ValueError("Wrong scoring schema or batch size")
        *inputs, _, _ = collate([(*encode_row(row), 0, 0) for row in rows])
        logits, policy = model(*(tensor.to(device) for tensor in inputs))
        values = logits.sigmoid().tolist()
        policies = policy.tolist()
        print(json.dumps({"id": batch["id"], "rows": [
            {"value": value, "logits": scores[:len(row["actions"])]}
            for row, value, scores in zip(rows, values, policies)
        ]}, allow_nan=False), flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "directml", "cpu"], default="auto")
    parser.add_argument("--epochs", type=int, default=3, help="Additional epochs when resuming")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=83102)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--cts", action="store_true", help="Train the CTS PPO architecture with the decision pilot objective")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", action="store_true")
    source.add_argument("--initialize", type=Path, help="Start a new run from saved weights")
    parser.add_argument("--score", action="store_true", help="Score JSONL batches on stdin; use - for data")
    parser.add_argument("--upgrade", action="store_true", help="Use the experimental model with auxiliary targets")
    parser.add_argument("--mix", action="append", type=Path, default=[], help="Additional training dataset")
    parser.add_argument("--anchor", type=Path, help="Frozen policy used for KL regularization")
    parser.add_argument("--anchor-weight", type=float, default=0.5)
    parser.add_argument("--anchor-epochs", type=int, default=5)
    parser.add_argument("--online", action="store_true", help="Use advantage-weighted updates on collected self-play")
    objectives = parser.add_mutually_exclusive_group()
    objectives.add_argument("--advantage", action="store_true", help="Use signed terminal return minus the frozen behavior value on the original model")
    objectives.add_argument("--decision-advantage", action="store_true", help="Use paired Showdown comparisons for the policy target")
    objectives.add_argument("--stable-control", action="store_true", help="Positive weights based on the frozen match advantage")
    objectives.add_argument("--soft-pairs", action="store_true", help="Fit a distribution over simulator-compared joint actions")
    objectives.add_argument("--preference-pairs", action="store_true", help="Learn anchored preferences from matched terminal simulations")
    objectives.add_argument("--teacher-ce", action="store_true", help="Fit verified CTS teacher actions")
    objectives.add_argument("--teacher-value-only", action="store_true", help="Train only value and KL on the same CTS teacher rows")
    options = parser.parse_args()
    stable = options.stable_control or options.soft_pairs or options.preference_pairs or options.teacher_ce or options.teacher_value_only
    if stable and (not options.cts or not options.anchor or options.upgrade or options.score):
        parser.error("Stabilized objectives require CTS training with a frozen KL anchor")
    if options.cts and not (options.advantage or options.decision_advantage or stable):
        parser.error("--cts requires a CTS policy objective")
    if min(options.epochs, options.batch, options.width, options.layers, options.cpu_threads) < 1 or options.width % 4:
        parser.error("Use positive limits and a width divisible by four")
    if not 0 < options.lr < 1:
        parser.error("Learning rate must be between zero and one")
    if options.anchor_epochs < 1 or options.anchor_weight < 0:
        parser.error("Use a positive annealing duration and a nonnegative anchor weight")
    if (options.mix or options.online) and not options.upgrade:
        parser.error("Mixing and online updates require --upgrade")
    if options.anchor and not (options.upgrade or options.advantage or stable):
        parser.error("Anchoring requires --upgrade, --advantage or a stabilized objective")
    if (options.advantage or options.decision_advantage) and (options.upgrade or options.score):
        parser.error("Advantage objectives require training the original model")
    if options.score:
        if str(options.data) != "-" or options.resume or options.initialize:
            parser.error("--score expects - and an existing checkpoint")
        score_stream(options)
        sys.exit()
    if options.output.exists() != options.resume:
        parser.error("Provide a new checkpoint path or use --resume with an existing checkpoint")
    if options.upgrade:
        train_upgrade(options, sys.modules[__name__])
    else:
        train(options)
