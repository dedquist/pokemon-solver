/** Compatibility layer for frozen 3092-family and G37 weights. The only
 * inputs are the user's own requests from this battle and the public log.
 * The old encoder expects a small subset of Battle fields. Never expose a
 * simulator Battle or a private opponent object to it here.
 */
import type { Battle } from 'pokemon-showdown';
import type { eliteEncoder } from '../../src/elite-observation';
import type { View } from './menu';
import { dex,id,keys,observe } from './public';
import { recoverOwn } from './world';
import { formatid } from '../training-pool';

type Initial={species:string;nature:string;evs:Record<string,number>;maxhp:number;level:number;item:string};
type PP={pp?:number;maxpp?:number};
export class LegacyClient {
  private side?:View['side'];
  private base=new Map<string,Initial>();
  private slots=new Map<string,PP>();
  ambiguity=0;
  encode(v:View,commands:string[],encode:ReturnType<typeof eliteEncoder>){
    const {side,request:req,log}=v;
    if(req.side.id!==side||this.side&&this.side!==side||log.some(l=>/^\|(?:showteam|split|request)\|/.test(l)))
      throw Error('Wrong legacy observation');
    if(req.teamPreview){
      this.side=side;
      const {team,ambiguity}=recoverOwn(req);
      this.ambiguity=ambiguity;
      this.slots.clear();this.base.clear();
      for(const [i,p] of req.side.pokemon.entries()){
        const ref=team[i];
        if(this.base.has(p.ident))throw Error('Ambiguous own preview identity');
        this.base.set(p.ident,{species:ref.species,nature:ref.nature??'',evs:{...ref.evs},
          maxhp:Number(p.condition.split('/')[1]),level:ref.level??50,item:p.item??''});
      }
    }
    const state=observe(log,true);
    const pokemon=req.side.pokemon.map((p,i)=>{
      const init=this.base.get(p.ident);
      if(!init)throw Error('Missing own preview for legacy encoder');
      const current=state.mons.get(keys(side,p.ident));
      const species=dex.species.get(p.details.split(',')[0]);
      const moves=p.active?req.active?.[i]?.moves:undefined;
      const hp=/^(\d+)(?:\/(\d+))?(?: (\w+))?$/.exec(p.condition);
      if(!hp)throw Error('Unknown own HP');
      const moveSlots=(moves?.length?moves:p.moves.map(s=>({id:s}))).map((m:PP&{id:string})=>{
        const key=p.ident+'/'+id(m.id);
        if(m.pp!==undefined)this.slots.set(key,{pp:m.pp,maxpp:m.maxpp});
        const slots=this.slots.get(key);
        // Where PP has never been observed, only the initial full
        // fraction is known. Carry later observed PP on a switch.
        return {id:m.id,pp:slots?.pp??(req.teamPreview||!current?1:undefined),maxpp:slots?.maxpp??1};
      });
      return {species,ability:p.ability??p.baseAbility,baseAbility:p.baseAbility,item:p.item,
        types:current?.types??species.types,level:init.level,set:{evs:init.evs,nature:init.nature},
        lastItem:!p.item&&current?.consumed?init.item:'',storedStats:p.stats,
        status:hp[3]&&hp[3]!=='fnt'?hp[3]:'',hp:Number(hp[1]),maxhp:Number(hp[2]??init.maxhp),
        fainted:Number(hp[1])===0,boosts:current?.boosts??{},moveSlots,isActive:p.active,moves:p.moves,
        volatiles:Object.fromEntries([...(current?.effects??[])].map(([key])=>[key,true]))};
    });
    const requestState=req.teamPreview?'teampreview':req.forceSwitch?'switch':'move';
    const own={pokemon,active:req.side.pokemon.map((p,i)=>p.active?pokemon[i]:null).slice(0,2),
      activeRequest:req,requestState};
    const projection={turn:state.turn,log,format:{id:formatid},[side]:own};
    return encode(projection as unknown as Battle,side,commands);
  }
}
