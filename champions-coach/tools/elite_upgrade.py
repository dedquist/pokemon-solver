"""Experimental relational policy/value model and offline-to-self-play fit."""
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

MODEL = "factorized-attention/2"
AUX_TASKS = 10
AUX_CLASSES = 513


def kind_id(kind):
    value = 2166136261
    for char in kind:
        value = ((value ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return 1 + value % 32767


class EliteUpgrade(nn.Module):
    def __init__(self, base, width):
        super().__init__()
        self.base = base
        self.experts = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                                  nn.GELU(), nn.Linear(width, width)) for _ in range(3))
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
        self.matchup = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, width))
        self.critics = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1)) for _ in range(3))
        self.auxiliary = nn.Linear(width, AUX_TASKS * AUX_CLASSES)
        self.register_buffer("temperature", torch.ones(()))

    def _entities(self, state, mask, kinds, kind):
        selected = mask & (kinds == kind_id(kind))
        indices = selected.long().topk(min(6, state.shape[1]), dim=1).indices
        return state.gather(1, indices[..., None].expand(-1, -1, state.shape[-1])), selected.gather(1, indices)

    def components(self, state_cat, state_num, state_mask, action_cat, action_num, action_mask):
        state = self.base.embed(state_cat, state_num)
        kinds = state_cat[:, :, 0, 0] + 128 * state_cat[:, :, 0, 1]
        entities = (kinds == kind_id("own-mon")) | (kinds == kind_id("foe-mon"))
        moves = kinds == kind_id("move")
        for expert, selected in zip(self.experts, (entities, moves, ~(entities | moves))):
            state = state + expert(state) * (state_mask & selected)[..., None]
        midpoint = max(1, len(self.base.encoder) // 2)
        for index, block in enumerate(self.base.encoder):
            if index == midpoint:
                own, own_mask = self._entities(state, state_mask, kinds, "own-mon")
                foe, foe_mask = self._entities(state, state_mask, kinds, "foe-mon")
                own = own[:, :, None].expand(-1, -1, foe.shape[1], -1)
                foe = foe[:, None].expand(-1, own.shape[1], -1, -1)
                matchups = self.matchup(torch.cat((own, foe, own * foe), dim=-1)).flatten(1, 2)
                state = torch.cat((state, matchups), dim=1)
                state_mask = torch.cat((state_mask, (own_mask[:, :, None] & foe_mask[:, None]).flatten(1)), dim=1)
            state = block(state, state_mask)
        context = state[:, 0]
        actions = self.base.embed(action_cat, action_num)
        policy = self.base.policy(actions + self.base.context(context)[:, None, :]).squeeze(-1)
        critic = torch.cat([self.base.value(context), *(head(context) for head in self.critics)], dim=1)
        aux = self.auxiliary(context).reshape(-1, AUX_TASKS, AUX_CLASSES)
        return critic, policy.masked_fill(~action_mask, -10000), aux

    def forward(self, *inputs):
        critic, policy, _ = self.components(*inputs)
        probability = critic.sigmoid().mean(dim=1).clamp(1e-6, 1 - 1e-6)
        return probability.logit() / self.temperature, policy


def _read(paths, core):
    splits = {name: [] for name in ("train", "validation", "calibration")}
    pairs = {}
    metadata = []
    for path in paths:
        with path.open(encoding="utf-8-sig") as file:
            header = json.loads(next(file))
            if (header.get("schema"), header.get("buckets"), header.get("tokenFields"), header.get("scalars")) != (
                    core.SCHEMA, core.BUCKETS, core.FIELDS, core.SCALARS):
                raise ValueError(f"{path}: incompatible observations")
            metadata.append(header)
            for line in file:
                row = json.loads(line)
                split = row["split"]
                if pairs.setdefault(row["pair"], split) != split:
                    raise ValueError(f"{path}: a match appears in multiple splits")
                selected = row["selected"]
                if row["y"] not in (0, 0.5, 1) or not -1 <= selected < len(row["actions"]):
                    raise ValueError(f"{path}: invalid outcome or policy label")
                if selected == -1 and header.get("source") != "vgc-bench-public/1":
                    raise ValueError(f"{path}: missing verified action")
                aux = row.get("aux", [0] * AUX_TASKS)
                if len(aux) != AUX_TASKS or any(not isinstance(value, int) or not 0 <= value < AUX_CLASSES for value in aux):
                    raise ValueError(f"{path}: invalid auxiliary labels")
                splits[split].append(((*core.encode_row(row), row["y"], selected), aux))
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Both training and validation need complete matches")
    return splits, metadata


def _epoch(model, loader, device, anchor, kl_weight, online, optimizer=None):
    model.train(optimizer is not None)
    stats = torch.zeros(7, device=device)
    for core_batch, aux_target in loader:
        *inputs, y, selected = (tensor.to(device) for tensor in core_batch)
        aux_target = aux_target.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            critics, policy, aux = model.components(*inputs)
            value = critics.sigmoid().mean(dim=1)
            value_loss = F.binary_cross_entropy_with_logits(critics, y[:, None].expand_as(critics), reduction="none")
            if optimizer:
                keep = torch.rand_like(critics) < 0.75
                keep[:, 0] = True
                value_loss = (value_loss * keep).sum() / keep.sum()
            else:
                value_loss = value_loss.mean()
            legal = selected >= 0
            policy_loss = policy.sum() * 0
            if legal.any():
                errors = F.cross_entropy(policy[legal], selected[legal], reduction="none")
                weights = ((y[legal] - value[legal].detach()) / 0.5).exp() if online else torch.ones_like(errors)
                policy_loss = (errors * weights).sum() / weights.sum()
                distribution = policy[legal].log_softmax(dim=1)
                if anchor is not None and kl_weight > 0:
                    with torch.no_grad():
                        _, baseline = anchor(*inputs)
                    policy_loss += kl_weight * F.kl_div(distribution, baseline[legal].softmax(dim=1), reduction="batchmean")
                if online:
                    policy_loss += 0.01 * (distribution.exp() * distribution).sum(dim=1).mean()
            valid_aux = aux_target != 0
            aux_loss = F.cross_entropy(aux[valid_aux], aux_target[valid_aux]) if valid_aux.any() else aux.sum() * 0
            loss = value_loss + 0.25 * policy_loss + 0.2 * aux_loss
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
        with torch.no_grad():
            stats += torch.stack((F.binary_cross_entropy(value, y, reduction="sum"),
                                  (value - y).square().sum(), policy_loss * legal.sum(),
                                  ((policy.argmax(dim=1) == selected) & legal).sum(),
                                  aux_loss * valid_aux.sum(), legal.sum(), valid_aux.sum()))
    n = len(loader.dataset)
    logloss, brier, loss, hits, aux, labels, aux_labels = stats.tolist()
    return {"positions": n, "logLoss": logloss / n, "brier": brier / n,
            "policyLabels": int(labels), "policyLoss": loss / labels if labels else None,
            "policyAccuracy": hits / labels if labels else None, "auxLabels": int(aux_labels),
            "auxLoss": aux / aux_labels if aux_labels else None}


def _calibrate(model, loader, device):
    if not len(loader.dataset):
        return None
    logits, targets = [], []
    model.eval()
    with torch.no_grad():
        for core_batch, _ in loader:
            *inputs, y, _ = (tensor.to(device) for tensor in core_batch)
            critics, _, _ = model.components(*inputs)
            logits.append(critics.sigmoid().mean(dim=1).clamp(1e-6, 1 - 1e-6).logit())
            targets.append(y)
        logits, targets = torch.cat(logits), torch.cat(targets)
        candidates = torch.linspace(0.5, 3.0, 51, device=device)
        loss = F.binary_cross_entropy_with_logits(logits[None] / candidates[:, None],
                                                  targets.expand(len(candidates), -1), reduction="none").mean(dim=1)
        model.temperature.copy_(candidates[loss.argmin()])
        return {"positions": len(targets), "temperature": model.temperature.item(), "fitLogLoss": loss.min().item()}


def train_upgrade(args, core):
    device, _ = core.select_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    datasets = [args.data, *args.mix]
    with_files = []
    for path in datasets:
        with path.open("rb") as file:
            with_files.append(hashlib.file_digest(file, "sha256").hexdigest())
    digest = hashlib.sha256("".join(with_files).encode()).hexdigest()
    splits, metadata = _read(datasets, core)
    config = {"width": args.width, "layers": args.layers}

    def build(path, upgraded):
        base = core.EliteNet(**config)
        model = EliteUpgrade(base, args.width) if upgraded else base
        if path:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["schema"] != core.SCHEMA or checkpoint["modelConfig"] != config:
                raise ValueError("Incompatible checkpoint")
            version = checkpoint["modelVersion"]
            if version == core.MODEL:
                base.load_state_dict(checkpoint["model"])
            elif version == MODEL and upgraded:
                model.load_state_dict(checkpoint["model"])
            else:
                raise ValueError("Incompatible checkpoint model version")
        return model.to(device)

    model = build(args.initialize or (args.output if args.resume else None), True)
    anchor = None
    if args.anchor:
        saved = torch.load(args.anchor, map_location="cpu", weights_only=True)
        anchor = build(args.anchor, saved["modelVersion"] == MODEL).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    hparams = {"lr": args.lr, "batch": args.batch, "seed": args.seed, "online": args.online,
               "anchorWeight": args.anchor_weight, "anchorEpochs": args.anchor_epochs}
    first = 0
    if args.resume:
        checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
        if checkpoint["dataHash"] != digest or checkpoint["hparams"] != hparams:
            raise ValueError("Checkpoint, dataset or training settings differ")
        optimizer.load_state_dict(checkpoint["optimizer"])
        first = checkpoint["epoch"]

    def collate(examples):
        rows, auxiliary = zip(*examples)
        return core.collate(rows), torch.tensor(auxiliary, dtype=torch.long)

    validation = DataLoader(splits["validation"], batch_size=args.batch, collate_fn=collate)
    calibration = DataLoader(splits["calibration"], batch_size=args.batch, collate_fn=collate)
    for epoch in range(first, first + args.epochs):
        rng = torch.Generator().manual_seed(args.seed + epoch)
        train = DataLoader(splits["train"], batch_size=args.batch, collate_fn=collate, shuffle=True, generator=rng)
        kl = args.anchor_weight * max(0, 1 - epoch / args.anchor_epochs)
        result = {"epoch": epoch + 1, "anchorWeight": kl,
                  "train": _epoch(model, train, device, anchor, kl, args.online, optimizer),
                  "validation": _epoch(model, validation, device, None, 0, False),
                  "calibration": _calibrate(model, calibration, device)}
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise RuntimeError("Training produced non-finite parameters")
        core.save_checkpoint(args.output, {"schema": core.SCHEMA, "modelVersion": MODEL, "modelConfig": config,
                                           "epoch": epoch + 1, "dataHash": digest, "hparams": hparams,
                                           "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "metrics": result, "datasets": metadata})
        print(json.dumps(result, allow_nan=False), flush=True)
