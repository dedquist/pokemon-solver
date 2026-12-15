"""Label all 90 unordered legal CTS team choices with the released teacher."""
import argparse
import os
from pathlib import Path
import shutil
import time
from open_score import BUNDLE,SHA,Bridge,torch,np,handed_sheet,playable_sheet
from vgc_trainer.showdown.agent import sheet_tokens
from vgc_trainer.bring_value import OUTCOME_SEQ,value_probs
from preview_policy import PREVIEW,OPTIONS,canonical,decode
from results import ROOT,read,verified,digest,save


def closed_tokens(row):
    if any(not isinstance(s,str) or not s for s in row['enemies']) or len(row['enemies'])!=6:
        raise ValueError('Only public opposing species may be used')
    own=handed_sheet(row['own'],None)
    foe=playable_sheet([dict(name=s,species=s,item='',moves=[],ability='') for s in row['enemies']])
    if len(own)!=6:raise ValueError('Missing own species')
    return np.concatenate([sheet_tokens(own),sheet_tokens(foe,as_opponent=True,closed=True)])


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    raw=ROOT/args.source
    out=ROOT/args.id
    if (out/'complete.json').exists():raise FileExistsError('Refusing to overwrite')
    (out/'parts').mkdir(exist_ok=True,parents=True)
    (out/'source').mkdir(exist_ok=True)
    teacher=Bridge(BUNDLE/'models/ckpt_61000.pt',args.device)
    if teacher.agent.preview is None or teacher.agent.value_bring is None:raise ValueError('Missing value preview')
    net,temp=teacher.agent.value_bring
    order=[canonical(seq.tolist()) for seq in OUTCOME_SEQ]
    if sorted(order)!=OPTIONS or temp!=1.:raise ValueError('Incompatible preview menu')
    ids=[order.index(o) for o in OPTIONS]
    src=read(raw/'complete.json')
    cfg=verified(raw/'manifest.json',src['manifest'])
    if cfg['version']!=PREVIEW:raise ValueError('Expected public preview data')
    files={}
    for name in ['open_score.py','preview_policy.py','network.py','results.py','preview_labels.py']:
        path=Path(__file__).with_name(name)
        dest=out/'source'/name
        if not dest.exists():shutil.copyfile(path,dest)
        if digest(dest)!=digest(path):raise ValueError('Changed source')
        files[name]=digest(dest)
    external={f:digest(BUNDLE/'trainer/vgc_trainer'/(f+'.py')) for f in ('showdown/agent','showdown/sheets','bring_value','preview')}
    manifest=dict(args=vars(args),source=digest(raw/'complete.json'),version=PREVIEW,model=SHA,external=external,files=files,
                  plan=cfg['plan'],split=cfg['split'],vocabHash=cfg['vocabHash'],torch=str(torch.__version__))
    if (out/'manifest.json').exists():
        if read(out/'manifest.json')!=manifest:raise ValueError('Changed manifest')
    else:save(out/'manifest.json',manifest)
    done=0
    parts=[]
    started=time.monotonic()
    def report(phase,**extra):
        save(out/'status.json',dict(label=args.id,phase=phase,unit='lagval',done=done,total=src['rows'],updated=time.time(),
                                  seconds=time.monotonic()-started,**extra))
    lock=out/'running.pid'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        for i,part in enumerate(src['parts']):
            if (out/'STOP').exists():
                report('Pausad',paused=True)
                return
            data=verified(raw/'parts'/part['file'],part['hash'])
            if data['offset']*2!=done:raise ValueError('Missing block')
            rows=data['rows']
            dest=out/'parts'/(str(i).zfill(5)+'.npz')
            if not dest.exists():
                x=torch.from_numpy(np.stack([closed_tokens(row) for row in rows])).to(args.device)
                probs=value_probs(net.all_options(x,chunk=32),temp)[:,ids].cpu().numpy()
                if not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1.,atol=.00001):raise ValueError('Invalid mass')
                tokens=np.stack([decode(dict(**r,version=PREVIEW,vocabHash=cfg['vocabHash']),cfg['vocabHash']) for r in rows])
                with dest.with_suffix('.partial').open('wb') as f:
                    np.savez(f,tokens=tokens,prob=probs,seeds=np.array([r['seed'] for r in rows],np.int64),raw=part['hash'])
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(dest.with_suffix('.partial'),dest)
            with np.load(dest,allow_pickle=False) as rec:
                if str(rec['raw'])!=part['hash'] or len(rec['prob'])!=len(rows):raise ValueError('Changed examples')
            done+=len(rows)
            parts.append(dict(file=dest.name,hash=digest(dest)))
            report('Värderar 90 lagval per sida')
        if done!=src['rows']:raise ValueError('Missing positions')
        save(out/'complete.json',dict(manifest=digest(out/'manifest.json'),parts=parts,rows=done))
        report('Lagvalsetiketter klara',finished=True)
    except Exception:
        report('Avbruten',failed=True)
        raise
    finally:
        lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('source')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
