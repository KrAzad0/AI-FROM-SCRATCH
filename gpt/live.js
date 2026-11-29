// Live retrieval is separate from the tiny neural generator.
const url=(base,params)=>base+'?'+Object.entries(params).map(([k,v])=>encodeURIComponent(k)+'='+encodeURIComponent(v)).join('&');
async function json(u,signal,fetcher){const r=await fetcher(u,{signal,credentials:'omit',cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);const j=await r.json();if(j.error)throw Error(typeof j.error==='string'?j.error:j.error.info||'API error');return j;}
const clean=s=>String(s||'').replace(/\s+/g,' ').trim();
const topic=q=>q.replace(/^(please\s+)?(explain|define|tell me about|what (is|are|was|were)|who (is|was|are|were))\s+/i,'').replace(/[?!.]+$/,'').trim();
const datePart=x=>x?.['date-parts']?.[0]?.join('-')||'Date not supplied';
const result=(kind,text,sources)=>({kind,text,sources,retrievedAt:new Date().toISOString()});
export async function liveAnswer(input,{signal,fetcher=fetch}={}){
 const q=input.trim();if(!q)throw Error('Enter a question.');
 const get=u=>json(u,signal,fetcher);
 const weather=q.match(/^(?:(?:what(?:'s| is) (?:the )?)?weather|temperature|current weather)(?:\s+(?:today|now))?\s+(?:in|at|for)\s+(.+?)[?!.]*$/i);
 if(weather){
  const g=await get(url('https://geocoding-api.open-meteo.com/v1/search',{name:weather[1],count:'5',language:'en',format:'json'}));
  const p=g.results?.[0];if(!p)return result('Weather','No matching location. Try a city name.',[]);
  const endpoint=url('https://api.open-meteo.com/v1/forecast',{latitude:p.latitude,longitude:p.longitude,current:'temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,precipitation',timezone:'auto'});
  const w=await get(endpoint),c=w.current,u=w.current_units||{};if(!c)throw Error('No current weather data returned.');
  const val=k=>c[k]==null?'Unavailable':c[k]+' '+(u[k]||'');
  return result('Live weather',[p.name,p.admin1,p.country].filter(Boolean).join(', ')+'\nModel data time: '+c.time+' ('+w.timezone+')\nTemperature: '+val('temperature_2m')+'\nFeels like: '+val('apparent_temperature')+'\nHumidity: '+val('relative_humidity_2m')+'\nWind: '+val('wind_speed_10m')+'\nPrecipitation: '+val('precipitation')+'\nLocation is the top geocoding match; conditions are model estimates, not live sensor readings.',[{title:'Open-Meteo forecast API',url:endpoint},{title:'Open-Meteo documentation',url:'https://open-meteo.com/en/docs'}]);
 }
 if(/^(?:what(?:'s| is) (?:the )?)?(?:weather|temperature)\b/i.test(q))return result('Weather','Ask “weather in Chennai” with a specific city.',[]);
 const papers=q.match(/^(?:(latest|recent|new)\s+)?(?:research\s+)?(?:papers|publications|articles|research)(?:\s+(?:on|about|in|for))\s+(.+?)[?!.]*$/i);
 if(papers){
  const params={'query.bibliographic':papers[2],rows:'5',select:'DOI,title,author,published,container-title,type'};
  if(papers[1]){const d=new Date();d.setUTCFullYear(d.getUTCFullYear()-1);params.filter='from-pub-date:'+d.toISOString().slice(0,10)+',until-pub-date:'+new Date().toISOString().slice(0,10);}
  const j=await get(url('https://api.crossref.org/works',params));
  const items=(j.message?.items||[]).filter(x=>x.DOI&&x.title?.[0]);
  if(!items.length)return result('Research metadata','No matching records returned by Crossref.',[]);
  const sources=items.map(x=>({title:clean(x.title[0]),url:'https://doi.org/'+encodeURI(x.DOI)}));
  const text=items.map((x,i)=>{const a=(x.author||[]).slice(0,3).map(z=>[z.given,z.family].filter(Boolean).join(' ')).filter(Boolean).join(', ');return (i+1)+'. '+clean(x.title[0])+'\n'+(a||'Authors not supplied')+' | '+datePart(x.published)+' | '+clean(x['container-title']?.[0]||x.type||'')+'\nDOI: '+x.DOI;}).join('\n\n');
  return result('Live research metadata',text+'\n\nCrossref results ranked by relevance'+(papers[1]?' within the past year':'')+'. These are metadata, not reviewed full-text conclusions.',sources);
 }
 if(/^(?:what(?:'s| is) (?:the )?)?(?:current time|time now|today'?s date|current date|date today|what time is it)[?!.]*$/i.test(q))return result('Device clock',new Date().toLocaleString(undefined,{dateStyle:'full',timeStyle:'long'})+'\nFrom your device clock; not a network time measurement.',[]);
 if(/\b(?:latest news|breaking news|stock price|share price|live score|exchange rate|current president|current prime minister|today's news)\b/i.test(q))return result('Unsupported live category','No verified live source for that category in this version. Try a general knowledge query, weather in a city, or research papers on a topic.',[]);
 const term=topic(q);if(!term)return result('Encyclopedia','Enter a topic.',[]);
 const endpoint=url('https://en.wikipedia.org/w/api.php',{action:'query',generator:'search',gsrsearch:term,gsrlimit:'3',gsrnamespace:'0',prop:'extracts|info|pageprops',exintro:'1',explaintext:'1',exchars:'1200',inprop:'url',format:'json',formatversion:'2',origin:'*'});
 const j=await get(endpoint);
 const pages=(j.query?.pages||[]).filter(p=>p.extract&&!Object.hasOwn(p.pageprops||{},'disambiguation')).sort((a,b)=>(a.index??99)-(b.index??99));
 if(!pages.length)return result('Encyclopedia','No usable article was returned. Try a shorter topic or a more specific name.',[]);
 const p=pages[0];const sources=pages.map(x=>({title:x.title+' — Wikipedia',url:'https://en.wikipedia.org/?curid='+x.pageid}));
 return result('Live encyclopedia retrieval',p.title+'\n\n'+p.extract.trim()+'\n\nArticle introduction (Wikipedia, CC BY-SA; see linked article and history). This is an extract, not an independently verified or neural-generated answer.',sources);
}
