/** Simultaneous zero-sum subgames. One public mixed strategy across all sampled hidden worlds. */
export type Matrix={weight:number;values:number[][];prior:number[]};
export function normalize(weights:number[]) {
  if(!weights.length||weights.some(x=>x<0||!Number.isFinite(x)))throw Error('Invalid weights');
  const total=weights.reduce((a,b)=>a+b,0);
  if(!(total>0))throw Error('No probability mass');
  return weights.map(x=>x/total);
}
function regretMix(regrets:number[],base:number[]){
  const pos=regrets.map(r=>Math.max(0,r));
  return pos.some(x=>x>0)?normalize(pos):base;
}
const dot=(a:number[],b:number[])=>a.reduce((s,x,i)=>s+x*b[i],0);
const zeros=(n:number)=>Array.from({length:n},()=>0);
function validate(games:Matrix[],m:number){
  for(const g of games){
    if(g.values.length!==m||g.values.some(row=>row.length!==g.prior.length||
      row.some(x=>!(x>=0&&x<=1))))throw Error('Invalid simultaneous matrix');
  }
  return normalize(games.map(g=>g.weight));
}
export function payoff(games:Matrix[],policy:number[]){
  const p=normalize(policy);
  const weights=validate(games,p.length);
  let fixed=0,worst=0;
  games.forEach((g,k)=>{
    const ev=g.prior.map((_,j)=>p.reduce((s,x,i)=>s+x*g.values[i][j],0));
    fixed+=weights[k]*dot(normalize(g.prior),ev);
    // Opponent knows its hypothesis and our distribution, never our actual draw.
    worst+=weights[k]*Math.min(...ev);
  });
  return {fixed,worst,exposure:fixed-worst};
}
// Fit a worst reply for each information-compatible world without access
// to an actual draw. Score exactly that reply on independent rollout seeds.
export function auditResponse(fit:Matrix[],fresh:Matrix[],policy:number[]){
  const p=normalize(policy);
  const weights=validate(fit,p.length);
  const testWeights=validate(fresh,p.length);
  if(fit.length!==fresh.length||!weights.every((x,k)=>Math.abs(x-testWeights[k])<1e-10))
    throw Error('Mismatched worlds');
  let score=0,entropy=0;
  for(const x of p)if(x>0)entropy-=x*Math.log(x);
  const replies=fit.map((g,k)=>{
    const alt=fresh[k];
    if(g.prior.length!==alt.prior.length||!g.prior.every((a,j)=>a===alt.prior[j]))
      throw Error('Mismatched replies');
    const expected=g.prior.map((_,j)=>p.reduce((s,x,i)=>s+x*g.values[i][j],0));
    const choice=expected.indexOf(Math.min(...expected));
    score+=weights[k]*p.reduce((s,x,i)=>s+x*alt.values[i][choice],0);
    return choice;
  });
  const fixed=payoff(fresh,p).fixed;
  return {score,fixed,loss:fixed-score,replies,entropy};
}
export function solve(games:Matrix[],prior:number[],steps=128,risk=1) {
  const size=prior.length;
  const p0=normalize(prior),weights=validate(games,size);
  if(!Number.isInteger(steps)||steps<1||!(risk>=0&&risk<=1))throw Error('Invalid solve configuration');
  const q0=games.map(g=>normalize(g.prior));
  const rr=zeros(size),cc=q0.map(q=>zeros(q.length));
  const total=zeros(size),totalC=q0.map(q=>zeros(q.length));
  for(let t=0;t<steps;t++){
    const p=regretMix(rr,p0);
    const util=zeros(size);
    for(const [k,g] of games.entries()){
      const q=regretMix(cc[k],q0[k]);
      const reply=zeros(q.length);
      for(let i=0;i<size;i++){
        for(let j=0;j<q.length;j++)reply[j]+=g.values[i][j]*p[i];
      }
      const value=dot(reply,q);
      for(let j=0;j<q.length;j++){
        cc[k][j]=Math.max(0,cc[k][j]+value-reply[j]);
      }
      // Alternating regret matching plus. Opposing updates only use the
      // public mixed strategy, never a hidden sampled action.
      const mix=regretMix(cc[k],q0[k]).map((v,j)=>v*risk+q0[k][j]*(1-risk));
      for(let i=0;i<size;i++)util[i]+=weights[k]*dot(g.values[i],mix);
      for(let j=0;j<q.length;j++)totalC[k][j]+=mix[j]*(t+1);
    }
    const value=dot(util,p);
    for(let i=0;i<size;i++){
      rr[i]=Math.max(0,rr[i]+util[i]-value);
      total[i]+=p[i]*(t+1);
    }
  }
  const policy=normalize(total),response=totalC.map(normalize);
  const upper=Math.max(...policy.map((_,i)=>games.reduce((s,g,k)=>s+weights[k]*dot(response[k],g.values[i]),0)));
  const check=payoff(games,policy);
  return {policy,response,upper,lower:check.fixed*(1-risk)+check.worst*risk,...check};
}
