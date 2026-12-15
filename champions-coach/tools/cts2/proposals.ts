import { alternatives,changeMask,randomAt,isSwitch,sample } from './policy';

export function contrasts(menu:string[],played:number,p:number[],teacher:number[],seed:number) {
  if(new Set(menu).size!==menu.length||menu.length!==p.length||menu.length!==teacher.length||
     ![p,teacher].every(x=>x.every(k=>Number.isFinite(k)&&k>=0)&&Math.abs(1-x.reduce((s,v)=>s+v,0))<.0001))
    throw Error('Invalid comparison menu');
  const {expanded:control}=alternatives(menu,played,p,seed);
  const proposed=control.slice();
  const top=teacher.indexOf(Math.max(...teacher));
  // One substitution. Keep exactly the same change mask where possible.
  // Never drop the played action or an independently reserved switch contrast.
  const mutable=control.flatMap((idx,j)=>j>0&&(!isSwitch(menu[idx])||isSwitch(menu[top])||
    control.some(k=>k!==idx&&isSwitch(menu[k])))?[j]:[]);
  if(!control.includes(top)&&mutable.length){
    const same=mutable.find(k=>changeMask(menu[played],menu[control[k]])===changeMask(menu[played],menu[top]));
    const at=same??mutable[Math.floor(randomAt(seed,0,782019)*mutable.length)];
    proposed[at]=top;
  }
  return {control,proposed,top,indices:[...new Set([...control,...proposed])]};
}

export function responses(p:number[],draw:number){
  if(!p.length)return [{index:-1,weight:1}];
  if(p.some(v=>!Number.isFinite(v)||v<0)||Math.abs(p.reduce((a,b)=>a+b)-1)>1.e-6)
    throw Error('Invalid opponent probabilities');
  if(p.length<=3)return p.map((weight,index)=>({index,weight}));
  return [{index:sample(p,draw),weight:1}];
}

export function category(a:string,b:string) {
  const x=a.split(', '),y=b.split(', ');
  const flags=(p:string)=>p.split(' ').slice(2);
  const target=(p:string)=>flags(p).find(f=>/^-?\d+$/.test(f));
  const move=(p:string)=>p.split(' ').slice(0,2).join(' ');
  return {
    actor:changeMask(a,b),switch:isSwitch(b),
    target:x.some((p,i)=>p.startsWith('move ')&&move(p)===move(y[i])&&target(p)!==target(y[i])),
    mega:x.some((p,i)=>flags(p).includes('mega')!==flags(y[i]).includes('mega')),
    focus:!!target(y[0])&&Number(target(y[0]))>0&&target(y[0])===target(y[1])
  };
}
