"""Verify a finished series even after the working tree has moved on.

Keep code locally, refer to private game schedules, weights and the set
catalog by hash. Nothing is uploaded or extracted into the working tree.
"""
import argparse
from pathlib import Path
import hashlib
import sys
import zipfile
from results import ROOT,read,verified,digest,save,commit_file

PROJECT=ROOT.parents[2]
APP=ROOT.parents[1]


def key(path):
    resolved=(APP/path).resolve(strict=True)
    if not resolved.is_file() or not resolved.is_relative_to(PROJECT):
        raise ValueError('File outside project')
    return resolved.relative_to(PROJECT).as_posix()


def verify(name,create=False):
    if not name.replace('-','').isalnum():raise ValueError('Invalid series name')
    root=ROOT/name
    fingerprint=read(root/'fingerprint.json')['sha256']
    contract=verified(root/'lock.json',fingerprint)
    if (contract['name']!=name or contract['version']!='cts-locked-series/1'
        or digest(ROOT/(name+'.md'))!=contract['notes'] or digest(Path(sys.executable))!=contract['runtime']):
        raise ValueError('Analysis, runtime or version changed')
    bundle=root/'frozen-source.zip'
    index=root/'evidence.json'
    sources={}
    fixed={}
    for path,sha in contract['files'].items():
        # Keep a reference to the local public-set catalog but no team or replay data.
        if Path(path).is_absolute():
            fixed[path]=sha
        else:
            local=key(path) if create else (APP/path).resolve().relative_to(PROJECT).as_posix()
            if local in sources and sha!=sources[local]:raise ValueError('Conflicting source file')
            sources[local]=sha
    games=0
    results={}
    for job,spec in contract['jobs'].items():
        cfg=spec['cfg']
        if not job.replace('-','').isalnum() or cfg['contract']!=name:raise ValueError('Invalid registration')
        plan=ROOT/cfg['plan']
        fixed[str(plan/(cfg['split']+'.json'))]=spec['schedule']
        fixed[str(plan/'schedule-index.json')]=spec['index']
        fixed[str(ROOT/(job+'-config.json'))]=spec['configHash']
        folder=ROOT/job
        data=read(folder/'complete.json')
        manifest=verified(folder/'manifest.json',data['manifest'])
        if (manifest['contract']!=fingerprint or manifest['config']!=cfg
            or data['attempted']!=cfg['count'] or manifest['schedule']!=spec['schedule']
            or manifest['limit']!=contract['limit'] or manifest['sheets']!=contract['sheets']):
            raise ValueError('Different execution')
        for label,sha in spec['models'].items():
            entry=manifest['frozen'][label]
            if entry['hash']!=sha:raise ValueError('Model registry changed')
            fixed[entry['path']]=sha
        if len(set(p['file'] for p in data['parts']))!=len(data['parts']):raise ValueError('Repeated block')
        for p in data['parts']:
            if digest(folder/'parts'/p['file'])!=p['hash']:raise ValueError('Changed games')
        results[job]={k:digest(folder/k) for k in ('manifest.json','complete.json','report.json')}
        games+=data['attempted']
    for path,sha in fixed.items():
        key(path)
        if digest(APP/path)!=sha:raise ValueError('Changed local data dependency')
    if create:
        if index.exists() or bundle.exists():raise FileExistsError('Archive already exists')
        tmp=root/'frozen-source.pending'
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for file,sha in sorted(sources.items()):
                body=(PROJECT/file).read_bytes()
                if hashlib.sha256(body).hexdigest()!=sha:raise ValueError('Different original source: '+file)
                z.writestr(file,body)
        commit_file(tmp,bundle)
        save(index,dict(contract=fingerprint,archive=digest(bundle),results=results))
    info=read(index)
    if info!={'contract':fingerprint,'archive':digest(bundle),'results':results}:raise ValueError('Changed reports or sources')
    with zipfile.ZipFile(bundle) as z:
        if sorted(z.namelist())!=sorted(sources):raise ValueError('Incorrect archive inventory')
        for path,sha in sources.items():
            if hashlib.sha256(z.read(path)).hexdigest()!=sha:raise ValueError('Damaged source')
    return dict(series=name,sources=len(sources),verifiedInputs=len(fixed),reports=len(results),pairSlots=games)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--create',action='store_true')
    args=p.parse_args()
    print(verify(args.id,args.create))
