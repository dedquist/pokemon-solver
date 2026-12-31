/** Group inference by opponent while preserving assignment, seeds and training order. */
import type {Pair} from './cts2/schedule';
import type {Block} from './simulation_pool';

type Indexed={index:number,pair:Pair};
type Task=Pair&{playGroup?:Indexed[]};

export function orderedGames(data:Pair[],fixtures:{actor:string}[],resume:number,group:boolean,double:boolean){
  if(data.length!==fixtures.length||resume%16||resume<0||resume>=data.length)throw Error('Invalid collection window');
  const tasks:Task[]=[];
  // Bound out-of-order work. External games use their own scorer. Spread them
  // across blocks rather than making it wait and then flooding one process.
  for(let start=resume;start<data.length;start+=1536){
    const count=Math.min(1536,data.length-start);
    let order=Array.from({length:count},(_,i)=>start+i);
    if(group){
      const ext=order.filter(i=>fixtures[i].actor==='Open');
      const own=order.filter(i=>fixtures[i].actor!=='Open');
      own.sort((a,b)=>fixtures[a].actor.localeCompare(fixtures[b].actor));
      let i=0,j=0;
      order=order.map((_,k)=>(k+1)*ext.length>=(j+1)*count?ext[j++]:own[i++]);
    }
    const width=double?2:1;
    for(let i=0;i<order.length;i+=width){
      const indices=order.slice(i,i+width);
      const playGroup=indices.map(index=>({index,pair:data[index]}));
      tasks.push({...playGroup[0].pair,playGroup});
    }
  }
  return tasks;
}

export function restoreGames(tasks:Task[],resume:number,total:number,commit:(b:Block)=>void){
  const pending=new Map<number,unknown>();
  let next=resume;
  return {
    add({start,games}:Block){
      for(let j=0;j<games.length;j++){
        const entries=tasks[start+j].playGroup!;
        const group=games[j];
        if(!Array.isArray(group)||entries.length!==group.length)throw Error('Bad simulation group');
        entries.forEach(({index},k)=>{
          if(index<next||index>=total||pending.has(index))throw Error('Bad game index');
          pending.set(index,group[k]);
        });
      }
      while(next<total){
        const n=Math.min(16,total-next);
        const block=[];
        for(let i=0;i<n;i++){
          if(!pending.has(next+i))return;
          block.push(pending.get(next+i));
        }
        commit({start:next,games:block});
        for(let i=0;i<n;i++)pending.delete(next++);
      }
    },
    complete(){return next===total&&pending.size===0}
  };
}

export function groupedPlayer(play:(i:number,p:Pair)=>Promise<unknown>){
  return (i:number,p:Task)=>p.playGroup?Promise.all(p.playGroup.map(x=>play(x.index,x.pair))):play(i,p);
}
