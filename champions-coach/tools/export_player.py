import json,sys,hashlib,re
from pathlib import Path
import torch

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def extract(f,out,keys):
    raw=torch.load(f,weights_only=True,map_location='cpu')
    keep={k:raw[k] for k in keys if k in raw}
    assert all(type(v) in (float,bool,int) for v in keep['config'].values())
    assert len(keep['vocabHash'])==64
    keep['model']={k:t.detach().cpu().contiguous().clone() for k,t in raw['model'].items()}
    assert all(t.isfinite().all() for t in keep['model'].values())
    torch.save(keep,out)
    assert all(torch.equal(t,raw['model'][k]) for k,t in torch.load(out,weights_only=True)['model'].items())
    return digest(out)

if not __debug__:raise RuntimeError('Export requires integrity checks')
torch.set_num_threads(1)
src=Path(sys.argv[1])
output=Path('player')
output.mkdir(exist_ok=True)
manifest=json.loads((src/'Round01/manifest.json').read_bytes())
guest=sys.argv[2:3]==['--guest']
if guest:
    name=sys.argv[3]
    if not re.fullmatch(r'[\w-]+',name) or not name.startswith('Q'):
        raise ValueError('Expected an owned queue model')
    folder=src/('Elo-'+name)
    g=json.loads((folder/'elo.json').read_bytes())
    panel=src/'Lock-Round01/ranking.json'
    table=json.loads(panel.read_bytes())
    assert g['anchor']==digest(panel)==Path(str(panel)+'.sha256').read_text().strip()
    assert table['series']==manifest['contract'] and table['completeHash']==digest(src/'Round01/complete.json')
    assert g['opponents']==len(table['rows']) and g['n']==g['seeds']*g['opponents'] and g['seeds']>=32
    end=json.loads((folder/'complete.json').read_bytes())
    assert end['manifest']==digest(folder/'manifest.json') and end['complete']==g['seeds']
    manifest=json.loads((folder/'manifest.json').read_bytes())
    a=manifest['config']['opponent']
    assert manifest['sheets']=='CTS' and a['name']==g['name']==name and a['hash']==g['hash'] and not a.get('search')
    assert g['elo']>max(r['elo'] for r in table['rows'] if r['kind']=='context')
    row=dict(g,kind='context',gapCI=None)
    pos,n,clear=1,g['n'],False
elif len(sys.argv)>2:
    assert sys.argv[2]=='--dry-run'
    name='S27-Search'
    n=0
    clear=False
    pos=0
    row=dict(name=name,kind='context',ci=None,gapCI=[0,0],score=None,elo=None)
else:
    table=json.loads((src/'Lock-Round01/ranking.json').read_bytes())
    assert table['series']==manifest['contract'] and table['completeHash']==digest(src/'Round01/complete.json')
    pos,row=next((i,r) for i,r in enumerate(table['rows'],1) if r['kind']=='context')
    name=row['name']
    n=table['n']
    clear=table['clear']
if not guest:a=next(a for a in manifest['config']['arms'] if a['name']==name)
assert a['kind']=='context' and a['preview']=='P2' and a['temp']==a['previewTemp']==0
preview=a.get('bring',{}).get('name','P2')
assert re.fullmatch(r'P[0-9]+(?:-Queue)?',preview)
if a.get('bring'):assert a['bring']['hash']==manifest['frozen'][preview]['hash']
profile=dict(name=name,preview=preview,history=a.get('history',24),temperature=0,previewTemp=0,guard=True,
             damage=a.get('damage',False),champions=a.get('champions',False),benchUpdates=a.get('benchUpdates',False))
frozen={}
for key,kind,file,keys in [(name,'context','moves.pt','model modelVersion schema config vocabHash valueTemperature'),
                            (preview,'preview','preview.pt','model version config vocabHash options')]:
    path=src/key/'model.pt'
    assert digest(path)==manifest['frozen'][key]['hash']
    target=output/file
    frozen[key]=dict(path=target.as_posix(),kind=kind,hash=extract(path,target,keys.split()))
rating={k:row[k] for k in ['name','kind','score','elo','ci','gapCI']}
rating['guest']=guest
rating['hash']=frozen[name]['hash']
data=dict(profile=profile,model=rating['hash'],preview=frozen[preview]['hash'],frozen=frozen,
          rating=rating,n=n,rank=pos,clear=clear)
(output/'player.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
print(name,pos,n,[(k,v['hash']) for k,v in frozen.items()])