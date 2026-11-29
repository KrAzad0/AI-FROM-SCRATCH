import {createGPT,tokenize,pairs,vocab} from './model.js';
import {writeFileSync} from 'node:fs';
const m=new Map(vocab.map((x,i)=>[x,i]));
const data=pairs.flatMap(([q,a])=>{const x=tokenize('<bos> <user> '+q+' <assistant> '+a+' <eos>').map(t=>m.get(t));return x.slice(1).map((y,i)=>[x.slice(0,i+1),y]);});
const answer=data.filter(([x])=>x.includes(m.get('<assistant>')));
let model=createGPT(vocab.length),seed=91;
const next=()=>seed=(Math.imul(seed,1664525)+1013904223)>>>0;
const mean=()=>data.reduce((a,[x,y])=>a+model.loss(x,y),0)/data.length;
console.log('Initial loss',mean());
for(let i=0;i<5000;i++){const [x,y]=data[next()%data.length];model.train(x,y,.003);}
model.load(model.save());seed=91;
const rand=()=>next()/4294967296;
for(let i=0;i<22000;i++){const set=rand()<.8?answer:data;const [x,y]=set[Math.floor(rand()*set.length)];model.train(x,y,.0015);}
console.log('Final loss',mean());
writeFileSync(new URL('./checkpoint.json',import.meta.url),JSON.stringify(model.save()));
