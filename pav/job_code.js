const F = window.FREQ; const TAB=window.TAB, WORDS=window.WORDS, AMB=window.AMB;
const VOW = new Set(['a','e','i','o','u']);
const endsV = s => s.length>0 && (VOW.has(s[s.length-1]) || s.endsWith('o‘'));
const nV = s => (s.match(/o‘|[aeiou]/g)||[]).length;
const units = s => s.match(/o‘|g‘|sh|ch|ng|./g)||[];
const isCons = u => (u==='g‘'||u==='sh'||u==='ch'||u==='ng') || (/^[a-z]$/.test(u) && !VOW.has(u));
function condOk(s,c){ if(c==='any') return true; if(c==='V') return endsV(s); if(c==='C') return !endsV(s); if(c==='k') return s.endsWith('k'); if(c==='q') return s.endsWith('q'); return true; }
const ALL = TAB.concat([["mi","clitic",60,"CL","any"],["chi","clitic",60,"CL","any"],["ku","clitic",60,"CL","any"],["u","clitic",60,"CL","any"],["yu","clitic",60,"CL","any"],["gina","clitic",60,"CL","any"],["kina","clitic",60,"CL","any"],["qina","clitic",60,"CL","any"],["oq","clitic",60,"CL","any"]]);
function strip(w){ const out=[[w,null,[]]]; const st=[[w,99,null,[]]]; while(st.length){ const [rest,nxt,mode,chain]=st.pop(); if(chain.length>=6) continue; for(const [f,cls,slot,side,cond] of ALL){ if(!rest.endsWith(f)||rest.length-f.length<2) continue; const stem=rest.slice(0,rest.length-f.length); if(slot>=nxt||!condOk(stem,cond)) continue; if(side==='N'&&mode==='V') continue; if(side==='V'&&mode==='N') continue; if(side==='CL'&&chain.length) continue; let nm={'N':'N','V':'V','NF':'V','CL':null}[side]; const ch=[f].concat(chain); const m2=nm?nm:mode; out.push([stem,m2,ch]); st.push([stem,slot,m2,ch]); } } return out; }
const PRON={'un':'u','bun':'bu','shun':'shu','o‘shan':'o‘sha','mun':'bu'};
function restore(stem,chain){ const r=[stem]; if(!chain.length) return r; const first=chain[0]; if(PRON[stem]) r.push(PRON[stem]); const vi=VOW.has(first[0]); if(vi && nV(stem)>=2){ if(stem.endsWith('g‘')) r.push(stem.slice(0,-2)+'q'); else if(stem.endsWith('g')) r.push(stem.slice(0,-1)+'k'); } if(vi){ const u=units(stem); if(u.length>=3 && isCons(u[u.length-1]) && isCons(u[u.length-2])) for(const v of ['i','u','a']) r.push(u.slice(0,-1).join('')+v+u[u.length-1]); } return r; }
// UzDeriChains-Infl forms generated exactly as in eval_uzderichains.py
const INFL=[["lar","lar"],["larni","larni"],["i","si"],["ida","sida"],["imizdagi","mizdagi"],["ni","ni"]];
const NOM = window.NOM;
const allw = new Set(WORDS);
for (const s of NOM){ for (const [sc,sv] of INFL){ let f; if (endsV(s)) f=s+sv; else if (VOW.has(sc[0]) && nV(s)>=2 && s.endsWith('k')) f=s.slice(0,-1)+'g'+sc; else if (VOW.has(sc[0]) && nV(s)>=2 && s.endsWith('q')) f=s.slice(0,-1)+'g‘'+sc; else f=s+sc; allw.add(f); } }
const NC={N:new Set(), V:new Set()}; for (const [f,c,slot,side] of TAB){ if(side==='N') NC.N.add(c); else NC.V.add(c); }
function stats(s, side){ const mass={}; for (const [f,c,slot,sd,cond] of TAB){ if(side==='N'&&sd!=='N') continue; if(side==='V'&&sd==='N') continue; if(!condOk(s,cond)) continue; const x=F.get(s+f)||0; if(x>=2) mass[c]=(mass[c]||0)+x; } const ks=Object.keys(mass); if(!ks.length) return [0,0]; const n=NC[side].size; const tot=ks.reduce((a,k)=>a+mass[k],0); let H=0; for(const k of ks){ const p=mass[k]/tot; H-=p*Math.log(p);} return [ks.length/n, H/Math.log(n)]; }
const cand=new Set(); for (const w of allw) for (const [st,mode,ch] of strip(w)) for (const r of restore(st,ch)) cand.add(r);
const res={}; for (const s of cand){ const f=F.get(s)||0; if(f<2) continue; const [kn,hn]=stats(s,'N'); const [kv,hv]=stats(s,'V'); if(kn>0||kv>0) res[s]=[f,+kn.toFixed(3),+hn.toFixed(3),+kv.toFixed(3),+hv.toFixed(3)]; else res[s]=[f]; }
const amb={}; for (const s of AMB){ const f=F.get(s)||0; if(f) amb[s]=f; }
window.PAVRES={res, amb, nwords: allw.size, ncand: cand.size};
[allw.size, cand.size, Object.keys(res).length, Object.keys(amb).length, JSON.stringify(res).length, JSON.stringify(amb).length]
