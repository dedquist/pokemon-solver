"""Local-only reproducibility bundle. No model or game data is exported from the PC."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
import time
import zipfile
import importlib.metadata as md

from results import ROOT,digest,read,verified,save
APP=ROOT.parents[1]
SKIP={'.git','__pycache__','.pytest_cache','venv','.venv','.env','.idea','.vscode'}


def command(args):
    p=subprocess.run(args,capture_output=True,check=True,cwd=APP)
    return p.stdout.decode('utf8',errors='replace').strip()


def files():
    for name in ['bun.lock','package.json','tsconfig.json']:
        yield APP/name
    for folder,suffix in [('src',{'.ts','.mts'}),('tools',{'.py','.ts','.html','.mjs','.json'}),('test',{'.ts','.py'}),
            ('../champions-showdown-local',{'.ts','.mjs','.json'}),
            ('node_modules/pokemon-showdown',{'.js','.json','.txt','.ts','.md'}),
            ('runs/openvgc-v030/openVGCengine/trainer/vgc_trainer',{'.py','.txt','.json'}),
            ('runs/openvgc-v030/native',{'.pyd','.dll','.txt','.py','.json','.md'})]:
        top=(APP/folder).resolve()
        for src in sorted(top.rglob('*')):
            paths=set(src.relative_to(top).parts)
            if SKIP&paths or paths&{'runs','logs','teams','checkpoints','replays'}:continue
            if 'node_modules' in paths or src.is_symlink() or not src.is_file():continue
            if src.suffix.lower() not in suffix or src.name.startswith('.'):continue
            yield src
    bundle=APP/'runs/openvgc-v030/openVGCengine'
    for p in bundle.glob('LICENSE*'):yield p
    for p in [bundle/'MODEL_CARD.md',bundle/'models/manifest.json']:
        if p.is_file():yield p


def local_metadata():
    rows=[]
    for f in ROOT.glob('*/manifest.json'):
        if 'smoke' in f.parent.name:continue
        row=dict(experiment=f.parent.name,manifest=digest(f))
        for filename in ['complete.json','report.json','schedule-index.json']:
            path=f.parent/filename
            if path.exists():row[filename]=digest(path)
        rows.append(row)
    return sorted(rows,key=lambda x:x['experiment'])


def verify(folder):
    m=read(folder/'inventory.json')
    archive=folder/'sources.zip'
    if m['zip']!=digest(archive):raise ValueError('Altered archive')
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist())!=set(m['files']):raise ValueError('Incomplete source inventory')
        for k,v in m['files'].items():
            if hashlib.sha256(z.read(k)).hexdigest()!=v:raise ValueError('Altered '+k)
    return len(m['files'])


def main(args):
    if not args.id.replace('-','').isalnum():raise ValueError('Unsafe archive id')
    folder=ROOT/args.id
    if args.check:
        print(verify(folder),'files OK')
        return
    folder.mkdir(exist_ok=False)
    programs={}
    for name,path in [('python',sys.executable),('bun',args.bun)]:
        programs[name]=dict(version=command([path,'--version']),sha256=digest(Path(path)))
    env=dict(os=platform.platform(),cpus=os.cpu_count(),revision=command(['git','rev-parse','HEAD']),
        changes=command(['git','status','--porcelain','--','src','tools','test','tsconfig.json']),
        programs=programs,packages=sorted((d.name,d.version) for d in md.distributions()),
        extraPackages=sorted((d.name,d.version) for d in md.distributions(path=[str(APP/'runs/vgc-bench-deps')])),
        gpu=command(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']))
    save(folder/'environment.json',env)
    save(folder/'lineage.json',local_metadata())
    entries={}
    with zipfile.ZipFile(folder/'sources.zip','x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for path in [*files(),folder/'environment.json',folder/'lineage.json']:
            if not path.resolve().is_relative_to(APP.parent):raise ValueError('File outside project')
            name=path.resolve().relative_to(APP.parent).as_posix()
            if name in entries:raise ValueError('Duplicate source')
            data=path.read_bytes()
            entries[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
    save(folder/'inventory.json',dict(created=time.time(),files=entries,zip=digest(folder/'sources.zip')))
    print(verify(folder),'files read back and checked')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--bun',default='bun')
    p.add_argument('--check',action='store_true')
    main(p.parse_args())
