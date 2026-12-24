// A fly's day, no page: what it does and how often the handovers fail.
//   node tools/day.mjs <full body dir> [sim seconds] [seed] [wave every s]      NUMB=1: without the body's sensory neurons
//   CORD=<dir with cord.bin>: the nerve cord moves the legs; CORD=policy: flybody's walking policy does
import fs from 'node:fs'; import zlib from 'node:zlib'; import loadMujoco from '@mujoco/mujoco';
import { WasmPolicy } from '../walker.js'; import { legs, withGrooming } from './legs.mjs';
import { Flyer } from '../flyer.js';
import { Day, FOODS } from '../day.js';
import { addThings, BOUNDS } from '../things.js';
const dir=process.argv[2],T=+(process.argv[3]||120),seed=+(process.argv[4]||1),waveEvery=+(process.argv[5]||0);
const mujoco=await loadMujoco(); const vfs=new mujoco.MjVFS();
for(const f of fs.readdirSync(`${dir}/meshes`)) vfs.addBuffer(f,new Uint8Array(fs.readFileSync(`${dir}/meshes/${f}`)));
const m=mujoco.MjModel.from_xml_string(process.env.FLAT?fs.readFileSync(`${dir}/fly.xml`,'utf8'):addThings(fs.readFileSync(`${dir}/fly.xml`,'utf8')),vfs); const d=new mujoco.MjData(m); // FLAT=1: nothing on the table
const wasm=await WebAssembly.compile(fs.readFileSync('engine.wasm')),bytes=zlib.gunzipSync(fs.readFileSync('model/banc.gz')),n=JSON.parse(fs.readFileSync('model/neurons.json'));withGrooming(n);
const load=(p,shape)=>{const b=fs.readFileSync(p);const e=new WebAssembly.Instance(wasm).exports;return new WasmPolicy(e,new Float32Array(b.buffer,b.byteOffset,b.length/4),shape);};
const W=legs(mujoco,m,d,wasm);
const F=new Flyer(mujoco,m,d,JSON.parse(fs.readFileSync('policy/fly.json')),load('policy/fly.bin',[104,256,2,12]));
const b=new WebAssembly.Instance(wasm).exports;const p=b.alloc(bytes.length);new Uint8Array(b.memory.buffer,p,bytes.length).set(bytes);b.init(p,bytes.length,seed);
const D=new Day(mujoco,m,d,W,F,b,n,seed*7919);
if(process.env.HELPLESS)D.helpless=true; if(process.env.NUMB)D.numb=true; // the body's sensory neurons stay silent
if(process.env.WAVETEST){ // the hand table: per side and speed, a standing fly, far from the things on the table. How far the hand still is when the fly leaves the table, and how near it ever comes
  const trials=+process.env.WAVETEST,mean=a=>a.length?a.reduce((x,y)=>x+y)/a.length:NaN;
  const degOf=s=>2*Math.atan2(4.2,Math.max(s-1.1,.5))*180/Math.PI,gfSet=new Set(n.life.GF);
  for(const [name,side] of [['front',0],['left',1.2],['right',-1.2]])for(const sp of [15,30,45,60]){let jumps=0,fast=0,touched=0,gone=[],near=[],gfDeg=[],leftDeg=[];
    for(let i=0;i<trials;i++){D.hunger=0;D.bored=0;D.dust.clear();D.reset(-80,-60,D.rnd()*6.28);D.calm();const t0=D.t;while(D.t<t0+.8){D.goal=null;D.bored=0;D.step();}D.goal=null;D.bored=0;D.jumps=D.fastJumps=D.touched=0;D.wave(side,sp);let off=null,gfAt=null,min=99;
      while(D.object){D.bored=0;const spk=D.step();const o=D.object;if(!o)break;if(gfAt===null)for(let j=1;j<spk.length;j+=2)if(gfSet.has(spk[j])){gfAt=o.s;break;}const q=F.position();min=Math.min(min,Math.hypot(...q.map((v,k)=>v-o.at[k])));if(off===null&&D.life.mode==='launch')off=o.s;}
      if(D.jumps)jumps++;if(D.fastJumps)fast++;touched+=D.touched;if(gfAt!==null)gfDeg.push(degOf(gfAt));if(off!==null){gone.push(off);leftDeg.push(degOf(off));}near.push(min);}
    console.log(JSON.stringify({side:name,speed:sp,trials,jumped:jumps,fast,left:gone.length,touched,handAt:+mean(gone).toFixed(1),gfDeg:+mean(gfDeg).toFixed(1),leftDeg:+mean(leftDeg).toFixed(1),nearest:+mean(near).toFixed(1),least:+Math.min(...near).toFixed(1)}));}
  process.exit(0);
}
for(const [x,y] of FOODS)D.addFood(x,y);
if(process.env.NODUST)D.throwDust=()=>{};   // landings stir up no dust
let last='',next=waveEvery||1e9,t0=performance.now(),meals=0,was=null,flights=0,time={};
const log=s=>console.log(D.t.toFixed(2).padStart(7),s);
// insideBounds_s: time inside the cylinder round a thing: next to it, on it, or (FLAT=1) through it
const PICS=BOUNDS;let inPics=0,inPicsAt=[];
let pb=0,trace=[],spk={},perch=0;while(D.t<T){{const q=F.position();if(PICS.some(([a,b,r,h])=>Math.hypot(q[0]-a,q[1]-b)<r&&q[2]<h)){if(inPics%1000===0)inPicsAt.push(`${D.t.toFixed(0)}:${D.life.mode}:${q.map(x=>x.toFixed(1))}`);inPics++;}}const before=D.life.mode;const u0=D.life.up(),z0=F.position()[2],m0=D.life.t;if(before==='walk'&&Math.round(D.t*1000)%100===0){trace.push(`${D.t.toFixed(1)}:v${D.life.speed.toFixed(1)} y${D.life.yaw.toFixed(1)} u${u0.toFixed(2)} z${z0.toFixed(2)} m${D.mouth.MN9.rate.toFixed(0)}${D.eating?'E':''}`);if(trace.length>12)trace.shift();}const sp=D.step();spk[before]=(spk[before]||0)+sp.length/2;const l=D.life;if(l.mode==='walk'&&l.floor>0)perch+=1e-3;if((D.putBacks||0)>pb){pb=D.putBacks;log(`PUTBACK from ${before} t ${m0.toFixed(2)} up ${u0.toFixed(2)} z ${z0.toFixed(2)} | ${trace.join(' ')}`);trace=[];}time[l.mode]=(time[l.mode]||0)+1e-3;
  if(l.mode!==before){log(`${before} -> ${l.mode} at ${F.position().map(x=>x.toFixed(1))} up ${l.up().toFixed(2)} goal ${D.goal?D.goal.why:'-'} hunger ${D.hunger.toFixed(2)}`);if(l.mode==='launch')flights++;}
  const g=(D.goal?D.goal.why:'-')+(D.eating?' eating':'');if(g!==last){log(`wish ${g} oDN1 ${D.oDN1.rate.toFixed(1)} MN9 ${D.mouth.MN9.rate.toFixed(1)} hunger ${D.hunger.toFixed(2)}`);last=g;}
  if(D.eating&&!was)meals++;was=D.eating;
  if(D.t>next){next+=waveEvery;D.wave([0,1.2,-1.2][Math.floor(D.rnd()*3)]);log(`WAVE in ${l.mode}`);}
}
console.log(JSON.stringify({T,flights,meals,food:D.foods.length,hunger:+D.hunger.toFixed(2),putBacks:D.putBacks||0,getUps:D.getUps||0,searches:D.searches||0,grooms:D.grooms||0,wiped:D.dust.wiped,jumps:D.jumps||0,touched:D.touched||0,calms:D.calms||0,insideBounds_s:inPics/1000,inPicsAt,onThings_s:+perch.toFixed(1),time:Object.fromEntries(Object.entries(time).map(([k,v])=>[k,+v.toFixed(1)])),spikesPerS:Object.fromEntries(Object.entries(spk).map(([k,v])=>[k,Math.round(v/time[k])])),speed:+(T/((performance.now()-t0)/1000)).toFixed(2)}));
