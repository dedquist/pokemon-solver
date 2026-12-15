"""Read-only loopback monitor for run-cts-night.py."""
import argparse
import hashlib
from functools import lru_cache
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def g37_point(directory, state):
    root = Path(__file__).resolve().parents[1]
    reference = root / "runs/elite-gpu/league-night/model-37.pt"
    if hashlib.sha256(reference.read_bytes()).hexdigest() != "24f26f6a91af546af47249797ad36fa2ab37a9bfb8b206fe0cf6f426bb4d63b2":
        raise ValueError("G37 hash mismatch")
    output = directory.resolve() / f"g37-trend-{state['block']}.jsonl"
    bun = Path.home() / ".pokemon-solver-benchmark-tools/node_modules/bun/bin/bun.exe"
    child = subprocess.Popen([bun, "run", "tools/collect-cts-block.ts", output, sys.executable,
                              state["current"], reference, "624159", "8", "8", "arena"],
                             cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if child.wait(timeout=16):
            raise ValueError("Arena failed")
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
        raise
    pairs = [json.loads(line)["scores"] for line in output.read_bytes().splitlines()]
    complete = [sum(pair)/2 for pair in pairs if len(pair) == 2 and None not in pair]
    return dict(block=state["block"], minute=round(state["elapsed"]/60),
                complete=len(complete), attempted=len(pairs),
                score=sum(complete)/len(complete) if complete else None)


def track_reference(directory):
    history = directory / "reference-trend.json"
    while True:
        try:
            data = json.loads(history.read_bytes()) if history.exists() else {"points": [], "checked": 0}
            state = json.loads((directory / "progress.json").read_bytes())
            now = time.time()
            first = data["points"][-1]["last"] + 1 if data["points"] else 2
            last = state["block"]
            def persist():
                temp = history.with_suffix(".tmp")
                temp.write_text(json.dumps(data), encoding="utf-8")
                temp.replace(history)
            active = last and now - state.get("updated", 0) < 180 and now - state["start"] < 24600
            if active and now-data.get("g37Checked",0)>=5400 and data.get("reserved",0)+22<=140:
                data.update(g37Checked=now,reserved=data.get("reserved",0)+22)
                persist()
                try:
                    point = g37_point(directory,state)
                except (ValueError,OSError,subprocess.SubprocessError) as error:
                    point = dict(block=last,minute=round(state["elapsed"]/60),error=type(error).__name__)
                data.setdefault("g37",[]).append(point)
                persist()
            if (active and last >= first and now - data["checked"] >= 5400 and
                    now - state["start"] >= 1000 and data.get("reserved", 0) + 5 <= 140):
                data.update(checked=now, reserved=data.get("reserved", 0) + 5)
                persist()
                job = subprocess.run([sys.executable, Path(__file__).with_name("cts-reference-trend.py"),
                                      directory, str(first), str(last)], capture_output=True,
                                     timeout=3.5, check=True)
                point = json.loads(job.stdout)
                point["minute"] = round((state["updated"] - state["start"]) / 60)
                data["points"].append(point)
                persist()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
        time.sleep(60)


def status(directory):
    state = json.loads((directory / "progress.json").read_bytes())
    report = directory / "result.json"
    arena = sorted(directory.glob("arena-*-*.jsonl"))
    pairs = completed = 0
    for path in arena:
        for line in path.read_bytes().splitlines():
            scores = json.loads(line)["scores"]
            pairs += 1
            completed += len(scores) == 2 and None not in scores
    updated = max([state.get("updated", state["start"])] +
                  [f.stat().st_mtime for f in arena] +
                  ([report.stat().st_mtime] if report.exists() else []))
    return dict(block=state["block"], games=state["games"], attempts=state["attempts"],
                decisions=state["decisions"], checkpoint=Path(state["current"]).name,
                updated=updated, age=max(0, time.time()-updated), pairs=pairs, complete=completed,
                planned=2*state.get("pairs", 0), start=state["start"],
                elapsed=state.get("elapsed", max(0, state.get("updated", state["start"])-state["start"])),
                result=json.loads(report.read_bytes())["references"] if report.exists() else None)


def extended_training(directory):
    base = directory.parent / "elite-gpu"
    plan_path = base / "cts-3092-noon-extension.json"
    if not plan_path.exists():
        return None
    plan = json.loads(plan_path.read_bytes())
    opening = base.parent.parent / plan["openingRun"]
    runs = [opening, *sorted(base.glob("cts-decision-pilot-3092-noon-*/"))]
    finished = provisional = 0
    round_number = 1
    for run in runs:
        if not run.is_dir():
            continue
        if run != opening:
            round_number = max(round_number, int(run.name.rsplit("-", 1)[-1]))
        result = run / "complete.json"
        if result.exists():
            summary = json.loads(result.read_bytes())
            finished += summary.get("newRows", summary["rows"])
            continue
        log = run.with_name(run.name + "-training.log")
        if not log.exists():
            continue
        with log.open("rb") as handle:
            length = handle.seek(0, 2)
            handle.seek(max(0, length - 8192))
            for line in reversed(handle.read().splitlines()):
                try:
                    entry = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(entry, dict) and "split" in entry and "rows" in entry:
                    provisional += entry["rows"]
                    break
    final = plan.get("finalRound") == round_number and (runs[-1] / "external-result.json").exists()
    return dict(deadline=plan["deadline"], forecast=int(plan["projectedTotalRows"]), final=final,
                finished=finished, provisional=provisional, round=round_number)


def display_opponent(opp):
    name = opp.get("display", opp["name"])
    if opp["name"] == "Open":
        name = "openVGCengine 0.3.0 · 61000"
    preview = (opp.get("bring") or {}).get("name", opp["preview"])
    temp = lambda t: "max" if t == 0 else "T" + str(t).replace(".", ",")
    select = "gemensamt " if opp.get("joint") else "villkorat " if opp["name"] in ("Open","Reply") and not opp["temp"] else ""
    return f"{name} · {select}{temp(opp['temp'])} · lagval {preview} {temp(opp.get('previewTemp', 1))}"


def displayed_contrasts(report, cfg, run, title, opponent):
    comparisons = []
    planned = [cfg["primary"]] if cfg.get("primary") else []
    for i, j in [*planned, *cfg.get("displayAlso", [])]:
        pair = next((p for p in report["differences"] if set(p["indices"]) == {i, j}), None)
        if not pair:
            continue
        est = pair["estimate"]
        forward = pair["indices"] == [i, j]
        interval = est["ci"] if forward else [-est["ci"][1], -est["ci"][0]]
        comparisons.append(dict(label=report["scores"][i]["name"], baseline=report["scores"][j]["name"],
            run=run, test=title, opponent=opponent, score=est["score"] if forward else -est["score"],
            ci=interval, complete=est["complete"]))
    return comparisons


@lru_cache(maxsize=512)
def _load_panel_file(path, stamp, size):
    return json.loads(path.read_bytes())


def panel_json(path):
    stat = path.stat()
    return _load_panel_file(path, stat.st_mtime_ns, stat.st_size)


def workstreams(root, runs):
    """Aggregate only scheduled jobs. Read summaries, never stream data or teams."""
    data = {}
    states = {row["runId"]: row for row in runs}
    for path in root.glob("*-config.json"):
        cfg = panel_json(path)
        if "smoke" in path.name.lower() or not ((cfg.get("both") or cfg.get("actorOnly")) and cfg.get("teach") and cfg.get("split","").startswith("train") and
                cfg.get("plan","").startswith("S6-") and cfg.get("id") == path.name[:-12]):
            continue
        job = cfg["id"]
        row = states.get(job,{})
        encoded = states.get(job.replace("S6-", "S6-data-", 1), {})
        label = "Egna beslut" if cfg.get("actorOnly") else "Insamling från båda sidor"
        pool = cfg.get("streamLabel") or ("A9" if job in ("S6-E", "S6-F") else "Svarspolicy" if cfg.get("actorOnly") else cfg["plan"])
        item = data.setdefault(pool,dict(id=pool, label=label, target=0, started=0, finished=0, attempts=0,
                                        matches=0, decisions=0, encoded=0, shards=0, issues=0))
        item["target"] += cfg["count"]
        item["shards"] += 1
        item["started"] += int(bool(row))
        item["finished"] += int(bool(encoded.get("finished")))
        item["attempts"] += row.get("attempted",0)
        item["matches"] += row.get("complete",0)
        item["decisions"] += row.get("mapped",0)
        path_info = root / job.replace("S6-", "S6-data-", 1) / "checkpoint.json"
        item["encoded"] += (panel_json(path_info) if path_info.is_file() else encoded).get("kept",0)
        item["issues"] += int(bool(row.get("failed") or encoded.get("failed")))
    return sorted(data.values(),key=lambda x:(x["finished"]==x["shards"],x["id"]))


def campaign_status(directory):
    """Return aggregate metrics only. Never serve raw manifests, teams or histories."""
    root = directory.parent / "cts2"
    current = root / "current.json"
    active = panel_json(current) if current.is_file() else None
    runs, differences, scores, validations, series = [], [], [], [], []
    stages = {}
    compare = {}
    for path in root.glob("*/status.json"):
        row = dict(panel_json(path))
        row["runId"] = path.parent.name
        if row["label"].isdigit():
            row["label"] = row["runId"]
        if "smoke" in row["runId"].lower() or row["runId"] == "M5-check":
            continue
        # Derive elapsed wall time and observation age without opening replay parts.
        manifest = path.parent / "manifest.json"
        if manifest.is_file():
            cfg_test = panel_json(manifest).get("config") if row.get("unit") == "spegelpar" else None
            if isinstance(cfg_test,dict) and cfg_test.get("plan") == "S2-smoke":
                continue
            row["start"] = manifest.stat().st_mtime
            row["wall"] = max(0, row["updated"] - row["start"])
        if row.get("preview"):
            row["preview"] = row["preview"].replace("CTS · CTS · ", "CTS · ")
        runs.append(row)
        if row.get("finished") and row["phase"] == "Träning och modellkontroll klara":
            completed = path.parent / "complete.json"
            if completed.exists():
                final = panel_json(completed)
                held = final.get("validation", {})
                if "kl" in held and "calibrated" in held:
                    args = panel_json(manifest).get("args", {}) if manifest.is_file() else {}
                    validations.append(dict(label=row["label"], games=held["games"], kl=held["kl"],
                        reply=held.get("replyTop1") if args.get("reply",0) > 0 else None, raw=held["raw"]["brier"]["mean"],
                        calibrated=held["calibrated"]["brier"]["mean"], rows=final["trainingRows"],
                        steps=final["steps"], trainingSeconds=final["trainingSeconds"], updated=row["updated"]))
        published = path.parent / "dashboard.json"
        if published.exists():
            result = panel_json(published)
            report_file = path.parent / "report.json"
            if report_file.is_file():
                report = panel_json(report_file)
                primary = next((p for p in report["differences"] if p.get("primary")), None)
                scores_for_test = [dict(x) for x in result.get("scores", [])]
                cfg = panel_json(manifest)["config"]
                opposition = display_opponent(report["opponent"])
                title = cfg["purpose"]
                comparisons = displayed_contrasts(report, cfg, path.parent.name, title, opposition)
                if not comparisons:
                    comparisons = [dict(x) for x in result.get("differences", [])]
                named = {v["name"]:v["policy"] for v in report["scores"]}
                for metric in scores_for_test:
                    metric["opponent"] = opposition
                    policy = named.get(metric.get("modelId"), {})
                    metric["openingTemp"] = policy.get("previewTemp",1)
                    metric["preview"] = (policy.get("bring") or {}).get("name", metric.get("preview"))
                    metric["kind"] = policy.get("kind")
                # A descriptive timeline with identical development pairs and rival.
                # Require full coverage and the same schedule for every point.
                if (cfg["plan"] == "S2-01" and cfg["split"] == "dev" and cfg["offset"] == 0 and
                    cfg["count"] == 512 and report["opponent"] ==
                        {"name":"Open", "kind":"open", "temp":1,"preview":"Open"} and report["allComplete"] == 512):
                    stages[path.parent.name] = (report["schedule"], scores_for_test)
                # Only compare independent playback under identical
                # opening, draw, timing, mirror and observation contracts.
                opp = report["opponent"]
                if (cfg["plan"] == "S2-01" and cfg["split"] == "dev" and cfg["offset"] == 0 and
                    cfg["count"] == report["allComplete"] == 512 and opp.get("kind") == "open" and
                    opp["preview"] == "Open" and opp["temp"] == opp.get("previewTemp",1) == 0 and
                    not opp.get("joint") and report["limit"] == 3000 and cfg.get("guard") and
                    cfg.get("projection") and cfg.get("client") and cfg.get("retry")):
                    preview = (cfg.get("previewer") or {}).get("hash")
                    for metric in scores_for_test:
                        policy = named.get(metric.get("modelId"), {})
                        if (policy.get("kind") != "context" or policy.get("preview") != "P2" or
                            policy.get("bring") or policy.get("search") or policy.get("temp") != 0 or
                            policy.get("previewTemp",1) != 0 or not preview):
                            continue
                        key = (report["schedule"],preview)
                        registry = compare.setdefault(key, {})
                        prior = registry.get(policy["name"])
                        if prior and prior[0] <= row["updated"]:
                            continue
                        registry[policy["name"]] = (row["updated"],dict(metric,modelId=policy["name"],run=path.parent.name))
                for metric in [*scores_for_test, *comparisons]:
                    metric["run"] = path.parent.name
                # Retain exact scores on the same pair intersection. Never
                # compare two separately rounded marginal percentages.
                if primary and scores_for_test:
                    main = report["scores"][primary["indices"][0]]
                    timing = main["candidate"]
                    estimate = primary["estimate"]
                    adjusted = estimate.get("adjusted", estimate)
                    series.append(dict(id=path.parent.name, updated=row["updated"],
                        stage=report["modelSelection"], contract=cfg.get("contract"),purpose=scores_for_test[0]["test"],
                        opponent=scores_for_test[0]["opponent"], label=primary["arm"],
                        baseline=primary["baseline"], value=primary["a"], reference=primary["b"],
                        complete=estimate["complete"], score=estimate["score"], ci=estimate["ci"],
                        adjusted=adjusted["ci"], confidence=1-adjusted["alpha"],
                        attempted=report["attempted"], allComplete=report["allComplete"],
                        seconds=report["seconds"], late=timing["late"], p95=timing["p95"],
                        maximum=timing["max"], version=report["version"], modes=timing["modes"],
                        recovered=timing.get("recovered",0), refused=sum(timing.get("refusals",{}).values()),
                        failures=main["failedPairs"], role=main["policy"]["kind"], limit=report["limit"],
                        plan=cfg["plan"], begin=cfg["offset"], guarded=bool(cfg.get("guard")),
                        simulations=timing.get("simulations",0), first=timing.get("firstP95"), why=timing.get("fallback",{}),
                        mirrorLate=main["opponent"].get("late",0), mirrorP95=main["opponent"].get("p95"),
                        otherMax=main["opponent"].get("max"), mirrorRetries=main["opponent"].get("recovered",0)))
                    comparisons.sort(key=lambda c:(c["label"]!=primary["arm"] or c["baseline"]!=primary["baseline"]))
                for d in comparisons:
                    d["updated"]=row["updated"]
                differences.extend(comparisons)
                scores.extend(scores_for_test)
    runs.sort(key=lambda row: row["updated"], reverse=True)
    if active and "smoke" in active["label"].lower():
        active = runs[0] if runs else None
    live = [r for r in runs if not any(r.get(k) for k in ("finished", "failed", "paused"))
            and time.time() - r["updated"] < 300 and not r["label"].startswith("S2-")]
    # Keep the main panel stable while independent workers checkpoint.
    live.sort(key=lambda r: (0 if r.get("unit","").endswith("uppdateringar") else
                             1 if r.get("unit") == "spegelpar" else 2 if "branches" in r else 3,r["label"]))
    if live:
        active = live[0]
    elif runs:
        active = next((r for r in runs if not r["label"].startswith("S2-")), runs[0])
    scores.sort(key=lambda s:s.get("order",0),reverse=True)
    series.sort(key=lambda r:r["updated"],reverse=True)
    differences.sort(key=lambda r:r["updated"],reverse=True)
    validations.sort(key=lambda r:r["updated"],reverse=True)
    prior = directory.parent / "elite-gpu"
    for label, folder, file, field, baseline in [
        ("T3-K", "noon-3", "external-paired-with-original.json", "candidate_minus_original", "3092"),
        ("D1-K", "teacher", "external-result.json", "againstBaseline", "T3-K"),
        ("R1-K", "preferences-10h-01", "external-result.json", "againstBaseline", "T3-K"),
    ]:
        path = prior / ("cts-teacher-3092-D1" if folder == "teacher" else "cts-decision-pilot-3092-" + folder) / file
        if path.exists():
            data = panel_json(path)
            if data.get(field):
                differences.append(dict(label=label, baseline=baseline, complete=data["complete"],
                                        test="Historiskt artprov", opponent="openVGCengine", **data[field]))
    ladder = []
    for rid, index, label in [
        ("R2-dev",0,"3092"), ("R2-dev",1,"T3"), ("V2-compare",0,"V2-J"), ("V2-compare",2,"V2-FJ"),
        ("V2-combined",0,"+ P2"), ("V2-combined",1,"+ P2 max"), ("V2-combined",2,"Båda max"),
    ]:
        if rid not in stages or "R2-dev" not in stages or stages[rid][0] != stages["R2-dev"][0]:
            continue
        if index < len(stages[rid][1]):
            ladder.append(dict(stages[rid][1][index], modelId=label))
    standard = max(compare.values(),key=len,default={})
    fixed = [entry for _,entry in sorted(standard.values(),key=lambda x:(x[0],x[1]["modelId"]))]
    return dict(current=active, parallel=live[1:], ladder=ladder, fixed=fixed, streams=workstreams(root,runs),
                history=[r for r in runs if r not in live][:160],
                differences=differences, scores=scores, validations=validations, series=series)


def queue_summary(directory):
    import sqlite3
    root=directory.parent/'training-queue'
    file=root/'queue.sqlite'
    if not file.exists():return None
    try:
        from contextlib import closing
        with closing(sqlite3.connect(file.as_uri()+'?mode=ro',uri=True,timeout=.2)) as db:
            rows=[]
            for job,mode,count,state,parent in db.execute("SELECT id,mode,count,state,parent FROM jobs ORDER BY id DESC LIMIT 50"):
                run=root/str(job)
                prog=run/'progress.json'
                end=run/'complete.json'
                rows.append(dict(job=job,mode=mode,count=count,state=state,parent=parent,
                    done=json.loads(prog.read_bytes())['done'] if prog.exists() else 0,
                    games=json.loads(end.read_bytes())['games'] if end.exists() else None))
            checks=[]
            for file in sorted((directory.parent/'cts2').glob('OtsCheck-*/result.json')):
                data=json.loads(file.read_bytes())
                checks.append({key:data[key] for key in ('job','complete','mean','ci','rejected')})
            return dict(paused=(root/'PAUSE').exists(),jobs=list(reversed(rows)),ots=checks,
                blocked=(directory.parent/'cts2/Round01/running.pid').exists())
    except (ValueError,KeyError,OSError,sqlite3.Error):return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=47844)
    args = parser.parse_args()
    from elo_board import Board
    board=Board(args.directory.parent/'cts2').start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = Path(__file__).with_suffix(".html").read_bytes()
                mime = "text/html; charset=utf-8"
            elif self.path == "/api/cts2":
                try:
                    body = json.dumps(dict(campaign_status(args.directory),elo=board.snapshot,trainingQueue=queue_summary(args.directory.resolve())), allow_nan=False).encode()
                except (OSError, KeyError, ValueError):
                    self.send_error(503)
                    return
                mime = "application/json"
            elif self.path == "/api/trend":
                path = args.directory / "reference-trend.json"
                body = path.read_bytes() if path.exists() else b'{"points":[]}'
                mime = "application/json"
            elif self.path == "/api/confirmation":
                run = args.directory.parent / "cts-3092-g37-confirm-30m"
                progress = run / "progress.json"
                result = run / "result.json"
                try:
                    body = json.dumps(dict(progress=json.loads(progress.read_bytes()),
                                           age=time.time()-progress.stat().st_mtime,
                                           result=json.loads(result.read_bytes()) if result.exists() else None)).encode()
                except (OSError,ValueError):
                    self.send_error(503)
                    return
                mime = "application/json"
            elif self.path == "/api/external":
                path = args.directory / "external-benchmark.json"
                data = json.loads(path.read_bytes()) if path.exists() else dict(
                    status="Inga externa matcher registrerade.", results=[])
                try:
                    data["trainingPlan"] = extended_training(args.directory)
                except (OSError, ValueError, KeyError):
                    data["trainingPlan"] = None
                body = json.dumps(data).encode()
                mime = "application/json"
            elif self.path == "/api/status":
                try:
                    body = json.dumps(status(args.directory)).encode()
                except (OSError, ValueError, KeyError):
                    self.send_error(503)
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *values):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=track_reference, args=(args.directory,), daemon=True).start()
    server.serve_forever()
