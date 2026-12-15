"""Verify preconditions for comparing two matched data-aggregation runs."""
import argparse
from results import ROOT,read,verified,digest


def verify_pair(left,right):
    configs=[]
    sources=set()
    for name in (left,right):
        folder=ROOT/name
        end=read(folder/'complete.json')
        manifest=verified(folder/'manifest.json',end['manifest'])
        if end.get('match')!=read(folder/'match.json') or end['hash']!=digest(folder/'model.pt'):
            raise ValueError('Altered model or match manifest')
        args=dict(manifest['args'])
        if args.pop('id')!=name:raise ValueError('Wrong run name')
        weights=args.pop('init')
        if not weights or not manifest['parent']:raise ValueError('Unmatched initialization')
        last=args['train'].pop()
        other=args.pop('match_to')
        if last==other or end['match']['other']!=other:raise ValueError('Bad pair')
        sources.add((last,other))
        for n,f in manifest['inputs'].items():
            if digest(ROOT/n/'complete.json')!=f:raise ValueError('Altered data')
        configs.append(dict(args=args,model=manifest['config'],files=manifest['files'],parent=manifest['parent'],
                        inputs=manifest['inputs'],steps=end['steps'],rows=end['trainingRows'],games=end['trainingGames'],
                        **{k:end['match'][k] for k in ('order','phases','sharedRows')}))
    if len(sources)!=2 or not all((b,a) in sources for a,b in sources) or configs[0]!=configs[1]:
        raise ValueError('Runs are not a matched comparison')
    return configs[0]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('left')
    p.add_argument('right')
    args=p.parse_args()
    pair=verify_pair(args.left,args.right)
    print({k:pair[k] for k in ('steps','rows','games','order','phases')})
