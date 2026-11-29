export function createGPT(vocabSize,seed=42,config={d:24,h:48,t:16}){
 const {d,h,t}=config; let s=seed>>>0; const rand=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);
 const shapes={E:[vocabSize,d],P:[t,d],Q:[d,d],K:[d,d],V:[d,d],O:[d,d],A:[d,h],B:[h,d],W:[d,vocabSize]};
 const p={},g={},m={},v={}; let step=0;
 for(const [k,[a,b]] of Object.entries(shapes)){p[k]=Float64Array.from({length:a*b},()=> (rand()*2-1)*Math.sqrt(6/(a+b)));g[k]=new Float64Array(a*b);m[k]=new Float64Array(a*b);v[k]=new Float64Array(a*b);}
 const zeros=n=>new Float64Array(n);
 const mv=(x,k)=>{const [a,b]=shapes[k],y=zeros(b); for(let i=0;i<a;i++)for(let j=0;j<b;j++)y[j]+=x[i]*p[k][i*b+j];return y;};
 const back=(x,k,dy)=>{const [a,b]=shapes[k],dx=zeros(a);for(let i=0;i<a;i++)for(let j=0;j<b;j++){g[k][i*b+j]+=x[i]*dy[j];dx[i]+=p[k][i*b+j]*dy[j];}return dx;};
 const add=(a,b)=>Float64Array.from(a,(x,i)=>x+b[i]);
 const dot=(a,b)=>a.reduce((z,x,i)=>z+x*b[i],0);
 const soft=x=>{const mx=Math.max(...x),y=Float64Array.from(x,z=>Math.exp(z-mx)),sum=y.reduce((a,b)=>a+b,0);return y.map(z=>z/sum);};
 const norm=x=>{const mean=x.reduce((a,b)=>a+b,0)/x.length;const inv=1/Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/x.length+1e-5);return {y:x.map(z=>(z-mean)*inv),inv};};
 const normBack=(n,dy)=>{const mean=dy.reduce((a,b)=>a+b,0)/dy.length,proj=dot(n.y,dy)/dy.length;return dy.map((z,i)=>n.inv*(z-mean-n.y[i]*proj));};
 function forward(ids){ids=ids.slice(-t);if(!ids.length||ids.some(i=>!Number.isInteger(i)||i<0||i>=vocabSize))throw Error("Invalid token IDs");const last=ids.length-1, x=ids.map((id,i)=>add(p.E.subarray(id*d,id*d+d),p.P.subarray(i*d,i*d+d))),nx=x.map(norm),q=mv(nx[last].y,"Q"),ks=nx.map(n=>mv(n.y,"K")),vs=nx.map(n=>mv(n.y,"V")),a=soft(ks.map(k=>dot(q,k)/Math.sqrt(d))),c=zeros(d);
  for(let i=0;i<ids.length;i++)for(let j=0;j<d;j++)c[j]+=a[i]*vs[i][j];
  const r=add(x[last],mv(c,"O")),nr=norm(r),u=mv(nr.y,"A"),f=u.map(z=>Math.max(0,z)),z=add(r,mv(f,"B")),nz=norm(z),logits=mv(nz.y,"W");return {ids,last,x,nx,q,ks,vs,a,c,r,nr,u,f,z,nz,logits};}
 function loss(ids,target){return -Math.log(Math.max(1e-30,soft(forward(ids).logits)[target]));}
 function train(ids,target,lr=.003){for(const a of Object.values(g))a.fill(0);const F=forward(ids),pr=soft(F.logits),L=-Math.log(Math.max(1e-30,pr[target]));pr[target]-=1;
  const dz=normBack(F.nz,back(F.nz.y,"W",pr)),df=back(F.f,"B",dz),du=df.map((z,i)=>F.u[i]>0?z:0),dr=add(dz,normBack(F.nr,back(F.nr.y,"A",du))),dc=back(F.c,"O",dr);
  const da=F.vs.map(z=>dot(dc,z)),avg=dot(F.a,da),ds=F.a.map((z,i)=>z*(da[i]-avg)/Math.sqrt(d)),dq=zeros(d),dx=F.x.map(()=>zeros(d));
  for(let i=0;i<F.ids.length;i++){for(let j=0;j<d;j++)dq[j]+=ds[i]*F.ks[i][j];const dk=F.q.map(z=>z*ds[i]),dv=dc.map(z=>z*F.a[i]);dx[i]=add(back(F.nx[i].y,"K",dk),back(F.nx[i].y,"V",dv));}
  dx[F.last]=add(dx[F.last],back(F.nx[F.last].y,"Q",dq));
  for(let i=0;i<F.ids.length;i++){let di=normBack(F.nx[i],dx[i]);if(i===F.last)di=add(di,dr);for(let j=0;j<d;j++){g.E[F.ids[i]*d+j]+=di[j];g.P[i*d+j]+=di[j];}}
  step++;const c1=1-.9**step,c2=1-.999**step;
  for(const k of Object.keys(p))for(let i=0;i<p[k].length;i++){const a=Math.max(-5,Math.min(5,g[k][i]));m[k][i]=.9*m[k][i]+.1*a;v[k][i]=.999*v[k][i]+.001*a*a;p[k][i]-=lr*(m[k][i]/c1)/(Math.sqrt(v[k][i]/c2)+1e-8);}
  return L;
 }
 function sample(ids,temp=.7,topK=8){let l=Array.from(forward(ids).logits);if(temp===0)return l.indexOf(Math.max(...l));let ix=l.map((_,i)=>i).sort((a,b)=>l[b]-l[a]).slice(0,topK),pr=soft(ix.map(i=>l[i]/temp)),r=rand();for(let i=0;i<ix.length;i++){r-=pr[i];if(r<=0)return ix[i];}return ix.at(-1);}
 function save(){return Object.fromEntries(Object.entries(p).map(([k,a])=>[k,Array.from(a,z=>+z.toFixed(7))]));}
 function load(w){for(const k of Object.keys(p)){if(!Array.isArray(w[k])||w[k].length!==p[k].length||w[k].some(z=>!Number.isFinite(z)))throw Error("Invalid checkpoint "+k);}for(const k of Object.keys(p)){p[k].set(w[k]);m[k].fill(0);v[k].fill(0);}step=0;}
 return {train,loss,sample,forward,save,load,parameterCount:Object.values(p).reduce((a,b)=>a+b.length,0),config};
}
export function tokenize(s){return s.toLowerCase().match(/<[^>]+>|[a-z0-9]+|[^\s]/g)||[];}
export const pairs=[
  [
    "what is gravity?",
    "gravity is the attraction between masses."
  ],
  [
    "what is a photon?",
    "a photon is a quantum of light."
  ],
  [
    "what is quantum mechanics?",
    "quantum mechanics describes matter and light at small scales."
  ],
  [
    "what is energy?",
    "energy is the capacity to do work."
  ],
  [
    "what is momentum?",
    "momentum is mass times velocity in classical mechanics."
  ],
  [
    "what is a wave function?",
    "a wave function describes a quantum state."
  ],
  [
    "what is an electron?",
    "an electron is a particle with negative electric charge."
  ],
  [
    "what is a matrix?",
    "a matrix is a rectangular array of numbers."
  ],
  [
    "what is a vector?",
    "a vector has components in a vector space."
  ],
  [
    "what is a derivative?",
    "a derivative measures the rate of change."
  ],
  [
    "what is an integral?",
    "an integral accumulates quantities over a domain."
  ],
  [
    "what is a transformer?",
    "a transformer uses attention to process tokens."
  ],
  [
    "what is attention?",
    "attention combines information from tokens using learned weights."
  ],
  [
    "what is a token?",
    "a token is a unit of text."
  ],
  [
    "what is a gpt?",
    "a gpt predicts the next token using a causal transformer."
  ],
  [
    "what is hydrogen?",
    "hydrogen is the lightest chemical element."
  ],
  [
    "what is a torus?",
    "a torus is a surface shaped like a ring."
  ],
  [
    "what is an attosecond?",
    "an attosecond is one billionth of a billionth of a second."
  ],
  [
    "hello",
    "hello i am a tiny language model."
  ],
  [
    "who are you?",
    "i am a small experimental gpt trained on a tiny corpus."
  ]
];
export const vocab=["<unk>","<bos>","<user>","what","is","gravity","?","<assistant>","the","attraction","between","masses",".","<eos>","a","photon","quantum","of","light","mechanics","describes","matter","and","at","small","scales","energy","capacity","to","do","work","momentum","mass","times","velocity","in","classical","wave","function","state","an","electron","particle","with","negative","electric","charge","matrix","rectangular","array","numbers","vector","has","components","space","derivative","measures","rate","change","integral","accumulates","quantities","over","domain","transformer","uses","attention","process","tokens","combines","information","from","using","learned","weights","token","unit","text","gpt","predicts","next","causal","hydrogen","lightest","chemical","element","torus","surface","shaped","like","ring","attosecond","one","billionth","second","hello","i","am","tiny","language","model","who","are","you","experimental","trained","on","corpus"];
export const metrics={"before":4.9355861191566195,"after":0.2417240354425554,"steps":27000,"examples":330,"parameters":10176,"vocab":108,"greedyPhoton":"a photon is a quantum of light .","roundTripError":1.5759492634492833e-9,"exactTrainingPrompts":20,"totalTrainingPrompts":20};
