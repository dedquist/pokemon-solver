/** Offline CTS pool only. Responses are always consumed in submission order. */
import {fileURLToPath} from 'node:url';
import {writeFileSync} from 'node:fs';
import {join} from 'node:path';
export class BinaryScorer {
  private p;
  private reader;
  private todo:any[]=[];
  private busy=false;
  private readonly pipeline=process.env.U19_PIPELINE==='1';
  private inFlight=0;
  private writes=Promise.resolve();
  private reads=Promise.resolve();
  private remainder=Buffer.alloc(0);
  private failure:any;
  private id=0;
  private readonly coalesce=process.env.U19_COALESCE==='1';
  private timing={count:0,encode:0,pipe:0,model:0,wait:0,decode:0,bytes:0};
  constructor(python:string,private job:string,device:string,threads:string,_:string,private max:number){
    this.p=Bun.spawn([python,fileURLToPath(new URL('./u19_binary.py',import.meta.url)),job,device],{stdin:'pipe',stdout:'pipe',stderr:'inherit'});
    this.reader=this.p.stdout.getReader();
  }
  evaluate(row:any){
    if(this.failure)return Promise.reject(this.failure);
    return new Promise<any>((resolve,reject)=>{
      this.todo.push({row,resolve,reject});
      this.schedule();
    });
  }
  private schedule(){
    if(!this.busy && !this.failure && this.todo.length && this.inFlight<(this.pipeline?2:1)){
      this.busy=true;
      setTimeout(()=>this.flush(),2);
    }
  }
  private async flush(){
    while(this.todo.length){
      // Drain worker messages together. Do not wait for a particular model,
      // which could deadlock the final request or a retry.
      if(this.coalesce && this.id>0 && this.todo.length<128)
        await Bun.sleep(1);
      const batch=this.todo.splice(0,this.max),id=++this.id;
      const timer=setTimeout(()=>this.p.kill(),60000);
      try{
        const start=performance.now();
        const raw:Buffer[]=[];
        const meta=batch.map(({row:{network,position:r}})=>{
          if(r.belief||r.singleton)throw Error('Unsupported request');
          const a=Buffer.from(r.tokens,'base64'),b=Buffer.from(r.links??'','base64');
          raw.push(a,b);
          return [network,r.version,r.vocabHash,a.length,b.length,r.foe,r.sets];
        });
        const header=Buffer.from(JSON.stringify(meta)),prefix=Buffer.alloc(12);
        prefix.writeUInt32LE(id);prefix.writeUInt32LE(header.length,4);
        prefix.writeUInt32LE(raw.reduce((s,b)=>s+b.length,0),8);
        const frame=Buffer.concat([prefix,header,...raw]);
        const sent=performance.now();
        const write=this.writes=this.writes.then(async()=>{
          this.p.stdin.write(frame);await this.p.stdin.flush();
        });
        const previous=this.reads;
        this.inFlight++;
        if(this.pipeline){this.busy=false;this.schedule()}
        const recv=this.reads=Promise.all([previous,write]).then(async()=>{
        const chunks:Buffer[]=[];
        let size=0,expected=Infinity;
        while(size<expected){
          const {value,done}=this.remainder.length?{value:this.remainder,done:false}:await this.reader.read();
          this.remainder=Buffer.alloc(0);
          if(done)throw Error('Pool terminated');
          chunks.push(Buffer.from(value));size+=value.length;
          if(size>=4&&expected===Infinity){
            expected=Buffer.concat(chunks).readUInt32LE(0);
            if(expected>32e6||expected<16)throw Error('Invalid size');
          }
        }
        const ready=performance.now(),all=Buffer.concat(chunks);
        const reply=all.subarray(0,expected);
        if(size>expected)this.remainder=Buffer.from(all.subarray(expected));
        if(reply.readUInt32LE(4)!==id)throw Error('Mismatched batch');
        size=expected;
        const result=[];
        let offset=16;
        for(const _ of batch){
          const n=reply.readUInt32LE(offset),value=reply.readFloatLE(offset+4);
          offset+=8;
          if(!n||offset+n*4>size)throw Error('Invalid logits');
          const logits=Array.from(new Float32Array(reply.buffer,reply.byteOffset+offset,n));
          result.push({logits,value});offset+=4*n;
        }
        if(offset!==size)throw Error('Trailing frame data');
        const t=this.timing;
        t.count++;t.bytes+=frame.length;t.encode+=sent-start;t.decode+=performance.now()-ready;
        if(id===1)t.wait=ready-sent;
        else {t.pipe+=ready-sent;t.model+=reply.readDoubleLE(8)}
        batch.forEach((q,i)=>q.resolve(result[i]));
        });
        await recv;
      }catch(e){this.failure=e;for(const q of [...batch,...this.todo.splice(0)])q.reject(e)}
      finally{clearTimeout(timer);this.inFlight--}
      if(this.pipeline){this.schedule();return}
    }
    this.busy=false;
  }
  async close(){
    this.p.kill();await this.p.exited;
    writeFileSync(join(this.job,'..','transport.json'),JSON.stringify(this.timing));
  }
}
