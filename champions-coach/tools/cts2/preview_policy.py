"""Independent preview model. One score per unordered pair of leads and reserves.
Inputs contain only the owner's request and six species in public preview order.
"""
import base64
import itertools
import json
import sys
from network import np,torch,nn,Block

PREVIEW='regmd-cts-bring/1'
ORDERS=list(itertools.permutations(range(6),4))
def canonical(t):
    return (*sorted(t[:2]),*sorted(t[2:]))
OPTIONS=sorted(set(map(canonical,ORDERS)))
TO_CATS=[OPTIONS.index(canonical(t)) for t in ORDERS]


class BringPolicy(nn.Module):
    def __init__(self,width=128,layers=3,heads=4,dropout=0.,condition=False):
        super().__init__()
        if width%heads or not 0<=dropout<1:raise ValueError('Invalid preview model')
        self.config=dict(width=width,layers=layers,heads=heads,dropout=dropout,condition=condition)
        d=width
        self.embedding=nn.Embedding(8192,24,padding_idx=0)
        self.token=nn.Sequential(nn.Linear(24*12+28,d),nn.LayerNorm(d))
        self.moves=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.mix=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.LayerNorm(d))
        self.blocks=nn.ModuleList([Block(d,heads) for _ in range(layers)])
        self.norm=nn.LayerNorm(d)
        self.lead=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,d))
        self.reserve=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,d))
        self.choose=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,1))
        self.register_buffer('pairs',torch.tensor(OPTIONS,dtype=torch.long),persistent=False)
        self.register_buffer('order',torch.tensor(TO_CATS,dtype=torch.long),persistent=False)
        if condition:
            self.condition=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,d))
            self.numbers=nn.Linear(28,d,bias=False)

    def forward(self,tokens):
        x=self.embedding(tokens[:,:,:12].long()).flatten(-2)
        x=nn.functional.dropout(x,p=self.config['dropout'],training=self.training)
        h=self.token(torch.cat([x,tokens[:,:,12:].float()/4096.],-1))
        if self.config['condition']:h=h+self.numbers(tokens[:,:,12:].float()/4096.)
        active=tokens[:,12:,0].ne(0)
        move=self.moves(h[:,12:])
        if self.config['condition']:
            # Cross every own move with every public enemy. Symmetric
            # pooling preserves permutation equivariance on both rosters.
            m=move[:,:,None,:].expand(-1,-1,6,-1)
            actor=h[:,:6].repeat_interleave(4,dim=1)[:,:,None,:].expand_as(m)
            foe=h[:,None,6:12,:].expand_as(m)
            move=move+self.condition(torch.cat([m,actor,foe,m*foe],-1)).mean(2)
        moves=(move*active.unsqueeze(-1)).reshape(len(h),6,4,-1).sum(2)*.5
        players=self.mix(torch.cat([h[:,:12],torch.cat([moves,torch.zeros_like(moves)],1)],-1))
        for layer in self.blocks:players=layer(players,tokens[:,:12,0].ne(0))
        players=self.norm(players)
        l1,l2,b1,b2=players[:,self.pairs].unbind(2)
        lead=self.lead(torch.cat([l1+l2,l1*l2],-1))
        back=self.reserve(torch.cat([b1+b2,b1*b2],-1))
        context=players.mean(1,keepdim=True).expand_as(lead)
        return self.choose(torch.cat([lead,back,lead*back,context],-1)).float().squeeze(-1)


def decode(row,vocab):
    if row['version']!=PREVIEW or row['vocabHash']!=vocab:raise ValueError('Wrong preview input')
    return np.frombuffer(base64.b64decode(row['tokens'],validate=True),dtype='<i2').reshape(36,40)


def load_preview(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['version']!=PREVIEW or ck['options']!=OPTIONS:raise ValueError('Wrong preview checkpoint')
    model=BringPolicy(**ck['config'])
    model.load_state_dict(ck['model'],strict=True)
    return model.eval().to(device),ck['vocabHash']


@torch.inference_mode()
def apply_preview(net,vocab,rows,device):
    data=np.stack([decode(r,vocab) for r in rows])
    logits=net(torch.from_numpy(data).to(device))
    # Every unordered outcome has exactly four legal orderings.
    return [dict(logits=x,value=.5) for x in logits[:,net.order].tolist()]


if __name__=='__main__':
    device=sys.argv[sys.argv.index('--device')+1]
    torch.set_num_threads(1)
    net,vocab=load_preview(sys.argv[2],device)
    for line in sys.stdin:
        data=json.loads(line)
        out=apply_preview(net,vocab,data['rows'],device)
        print(json.dumps(dict(id=data['id'],rows=out),allow_nan=False,separators=(',',':')),flush=True)
