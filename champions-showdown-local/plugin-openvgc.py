"""Inference-only bridge to the published openVGCengine v0.3.0 CTS policy."""
import json
import sys
from collections import OrderedDict
from pathlib import Path

root = Path(sys.argv[2]).resolve().parents[3]
bundle = Path(sys.argv[2]).resolve().parents[1]
sys.path[:0] = [str(root/"vgc-bench-deps"), str(root/"openvgc-v030/native"), str(bundle/"trainer")]
import torch
import numpy as np
from vgc_trainer.showdown.agent import Agent
from vgc_trainer.showdown.sheets import handed_sheet, playable_sheet, to_id
from vgc_trainer.showdown.requests import RequestMasks, SLOT_ACTIONS, team_choice
from vgc_trainer.showdown.tracker import Tracker

torch.set_num_threads(1)
agent = Agent(sys.argv[2], device="cpu", seed=552913)
agent.use_value_brings(1.0)
games = OrderedDict()
previews = {}


@torch.inference_mode()
def choose(rows):
    replies = [""] * len(rows)
    pending = []
    for i, row in enumerate(rows):
        x = row["openvgc"]
        req, side, key, lines = x["request"], x["side"], x["uid"], x["log"]
        if any(s.startswith(("|showteam|", "|split|")) for s in lines):
            raise ValueError("Unexpected private data")
        if req.get("teamPreview"):
            own = handed_sheet(req["side"]["pokemon"], None)
            for mon, p in zip(own, req["side"]["pokemon"]):
                mon["name"] = p["ident"].split(": ",1)[1]
            foe = [{"name":s,"species":s,"item":"","moves":[],"ability":""}
                   for line in lines if line.startswith("|poke|") and line.split("|")[2]!=side
                   for s in [line.split("|")[3].split(",")[0].removesuffix("-*")]]
            assert len(own)==len(foe)==6
            foe=playable_sheet(foe)
            cache_key=x.get("previewKey")
            if x.get("forced"):
                bring=[int(ch)-1 for ch in x["forced"].split()[1]]
                assert len(set(bring))==len(bring)==4 and all(0<=j<6 for j in bring)
            elif cache_key in previews:
                bring=previews[cache_key]
            else:
                bring=agent.choose_bring(own,foe,closed=True)
                if cache_key is not None:
                    previews[cache_key]=bring
            tracker=Tracker(side,own,foe,closed=True)
            tracker.feed(lines)
            games[key]=(tracker,bring,[to_id(own[j]["name"]) for j in bring])
            if len(games)>256: games.popitem(last=False)
            replies[i]=team_choice(bring)
        else:
            tracker,bring,names=games[key]
            games.move_to_end(key)
            try:
                for line in lines:
                    parts=line.split("|")
                    if len(parts)>=4 and parts[1] in ("switch","drag","replace"):
                        ident,details=parts[2:4]
                        player=ident[:2]
                        nickname=to_id(ident.split(": ",1)[1])
                        species=to_id(details.split(",")[0])
                        names_now=tracker.names[player]
                        if nickname not in names_now and names_now.count(species)==1:
                            names_now[names_now.index(species)]=nickname
                    tracker.feed([line])
                tracker.set_request(req)
                masks=RequestMasks(req,names,tracker)
                pending.append((i,tracker,bring,masks,tracker.observe(),req))
            except (ValueError, KeyError, IndexError) as error:
                replies[i]="tracker: "+str(error)[:65]
    if pending:
        masks=[p[3] for p in pending]
        inputs=tuple(torch.from_numpy(np.stack(arr)).to(agent.dev) for arr in zip(*(p[4] for p in pending)))
        inputs+= (torch.tensor([p[2] for p in pending],device=agent.dev),)
        bits=torch.tensor([[[bool(m.actions[s]>>a&1) for a in range(SLOT_ACTIONS)] for s in (0,1)] for m in masks],device=agent.dev)
        codes=torch.tensor([m.gimmick_codes() for m in masks],dtype=torch.int8,device=agent.dev)
        mins=torch.tensor([m.min_switches for m in masks],device=agent.dev)
        actions=agent.policy.act(inputs,bits,codes,mins,agent.gen,temperature=1)["actions"].tolist()
        for (i,tracker,_,mask,_,req),act in zip(pending,actions):
            cmd=mask.choice(act)
            tracker.note_choice(cmd)
            if req.get("forceSwitch"):
                parts=iter(cmd.split(", "))
                cmd=", ".join(next(parts) if forced else "pass" for forced in req["forceSwitch"])
            replies[i]=cmd
    return [{"logits":list(map(ord,cmd))} for cmd in replies]


for line in sys.stdin:
    batch=json.loads(line)
    rows = []
    for row in batch["rows"]:
        try:
            preview = row.pop("preview", None)
            if preview:
                choose([{"openvgc": preview}])
            rows.extend(choose([row]))
        except (ValueError, KeyError, IndexError, AssertionError, StopIteration):
            rows.append({"logits": []})
    print(json.dumps({"id": batch["id"], "rows": rows}), flush=True)
