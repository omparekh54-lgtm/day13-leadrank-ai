"use client";
import { useMemo, useRef, useState } from "react";
import { detectLabelColumn, exportRankedCSV, parseCSV, rankLeads, trainNumericLogistic, type Lead, type NumericModel, type RankedLead } from "@/lib/leadrank";

const demo = `lead_id,company,contact_name,job_title,source,budget,website_visits,days_since_activity,employees,converted
L-1,Northstar Foods,Anita Rao,Founder,Referral,180000,19,2,85,1
L-2,BluePeak Retail,Rohan Mehta,Operations Manager,Outbound,65000,4,18,120,0
L-3,Vertex Labs,Sana Khan,CTO,Demo Request,260000,27,1,55,1
L-4,GreenGrid Works,Dev Shah,Director,Inbound,140000,14,4,210,1
L-5,UrbanNest,Meera Iyer,Analyst,Cold Email,35000,2,31,45,0
L-6,Acme Exports,Vikram Sethi,Owner,Partner,220000,23,3,160,1
L-7,BrightCart,Priya Nair,Marketing Lead,Organic,70000,7,12,95,0
L-8,Orbit Services,Arjun Joshi,VP Sales,Inbound,190000,18,5,300,1
L-9,Silverline Tech,Nikita Bose,Manager,Outbound,50000,3,22,70,0
L-10,FreshRoute,Karan Malhotra,CEO,Referral,310000,31,1,130,1`;

function download(name:string, text:string){const b=new Blob([text],{type:"text/csv;charset=utf-8"});const u=URL.createObjectURL(b);const a=document.createElement("a");a.href=u;a.download=name;a.click();URL.revokeObjectURL(u);}
function fmt(v:unknown){if(typeof v==="number") return new Intl.NumberFormat("en-IN",{maximumFractionDigits:0}).format(v); return String(v??"—");}

export default function Home(){
  const [rows,setRows]=useState<Lead[]>([]); const [fileName,setFileName]=useState(""); const [error,setError]=useState("");
  const [label,setLabel]=useState<string|null>(null); const [model,setModel]=useState<NumericModel|null>(null); const [selected,setSelected]=useState<RankedLead|null>(null); const [capacity,setCapacity]=useState(20); const input=useRef<HTMLInputElement>(null);
  const ranked=useMemo(()=>rankLeads(rows,model),[rows,model]); const queue=ranked.slice(0,Math.max(1,capacity));
  const headers=rows[0]?Object.keys(rows[0]):[];
  const load=(text:string,name:string)=>{try{const parsed=parseCSV(text); if(!parsed.length) throw new Error("No data rows found."); if(parsed.length>15000) throw new Error("Please keep a browser session under 15,000 rows."); const lab=detectLabelColumn(parsed); const m=lab?trainNumericLogistic(parsed,lab):null; setRows(parsed);setFileName(name);setLabel(lab);setModel(m);setSelected(null);setError("");}catch(e){setError(e instanceof Error?e.message:"Could not read file");}};
  const onFile=async(f?:File)=>{if(!f)return;if(!f.name.toLowerCase().endsWith(".csv")){setError("LeadRank AI currently accepts CSV files so parsing stays transparent and browser-local.");return;}load(await f.text(),f.name);};
  const strongest=model?.features.map((f,i)=>({f,w:model.weights[i]})).sort((a,b)=>Math.abs(b.w)-Math.abs(a.w)).slice(0,4)??[];
  return <main>
    <header className="top"><div><span className="eyebrow">DAY 13 · DATA SCIENCE PRODUCT</span><h1>LeadRank <i>AI</i></h1></div><div className="privacy">● Browser-local analysis</div></header>
    {!rows.length ? <section className="hero">
      <div className="heroCopy"><span className="pill">Evidence-aware lead prioritization</span><h2>Work the <em>right leads</em> first — without pretending every CRM has enough data for AI.</h2><p>Upload a CRM export. If historical conversion labels are usable, LeadRank trains a transparent propensity model. If they are not, it falls back to an explicitly labeled heuristic triage score.</p><div className="actions"><button className="primary" onClick={()=>input.current?.click()}>Upload lead CSV</button><button className="secondary" onClick={()=>fetch("/sample-leads.csv").then(r=>r.text()).then(t=>load(t,"sample-leads.csv")).catch(()=>setError("Could not load demo."))}>Try trained-model demo</button><a className="linkBtn" href="/sample-leads.csv" download>Download labeled template</a></div><input ref={input} type="file" accept=".csv,text/csv" hidden onChange={e=>onFile(e.target.files?.[0])}/>{error&&<div className="error">{error}</div>}</div>
      <div className="heroCard"><div className="miniHead"><span>How scoring works</span><b>HONESTY LAYER</b></div><div className="mode"><strong>With historical outcomes</strong><span>Train numeric logistic propensity model + holdout ROC-AUC.</span></div><div className="mode"><strong>Without outcomes</strong><span>Transparent rule-based triage using recency, engagement, value, seniority and completeness.</span></div><div className="warning">Lead score ≠ purchase probability unless a valid trained model exists.</div></div>
    </section> : <>
      <section className="workspaceHead"><div><span className="eyebrow">{fileName}</span><h2>Prioritization workspace</h2><p>{rows.length.toLocaleString()} leads · {headers.length} columns · data stays in this browser session</p></div><div className="actions"><button className="secondary" onClick={()=>{setRows([]);setModel(null);setSelected(null)}}>New file</button><button className="primary" onClick={()=>download("leadrank-priority-queue.csv",exportRankedCSV(ranked))}>Export ranked CSV</button></div></section>
      <section className="metrics">
        <article><span>Scoring mode</span><strong>{model?"Trained model":"Heuristic triage"}</strong><small className={model?"good":"amber"}>{model?"STATISTICAL ESTIMATE":"HEURISTIC"}</small></article>
        <article><span>Historical label</span><strong>{label??"Not detected"}</strong><small>KNOWN FROM FILE</small></article>
        <article><span>Holdout ROC-AUC</span><strong>{model?model.auc.toFixed(3):"—"}</strong><small>{model?`${model.nTest} holdout rows`:"Needs ≥30 labeled rows"}</small></article>
        <article><span>Priority capacity</span><strong>{Math.min(capacity,ranked.length)}</strong><small>LEADS TO WORK NOW</small></article>
      </section>
      <section className="grid">
        <div className="panel queue"><div className="panelHead"><div><span className="eyebrow">ACTION QUEUE</span><h3>Highest-priority leads</h3></div><label>Team capacity <input type="range" min="1" max={Math.min(100,Math.max(1,ranked.length))} value={Math.min(capacity,Math.max(1,ranked.length))} onChange={e=>setCapacity(Number(e.target.value))}/><b>{Math.min(capacity,ranked.length)}</b></label></div>
          <div className="tableWrap"><table><thead><tr><th>#</th><th>Lead</th><th>Score</th><th>Why now</th><th></th></tr></thead><tbody>{queue.map(item=><tr key={item.rank} onClick={()=>setSelected(item)}><td>{item.rank}</td><td><b>{fmt(item.lead.company??item.lead.contact_name??item.lead.lead_id??`Lead ${item.rank}`)}</b><small>{fmt(item.lead.contact_name??item.lead.job_title??"")}</small></td><td><div className="score"><span style={{width:`${item.score}%`}}></span></div><b>{item.score.toFixed(1)}</b></td><td><small>{item.reasons[0]??"Composite evidence"}</small></td><td>›</td></tr>)}</tbody></table></div>
        </div>
        <aside className="panel insight"><span className="eyebrow">MODEL / METHOD CARD</span><h3>{model?"What drives the trained ranker":"Why this is heuristic"}</h3>{model?<><p>Numeric logistic regression trained locally from <b>{model.nTrain}</b> historical labeled rows. Holdout AUC is an estimate of ranking discrimination, not revenue lift.</p>{strongest.map(x=><div className="driver" key={x.f}><span>{x.f}</span><b className={x.w>=0?"up":"down"}>{x.w>=0?"↑":"↓"} {Math.abs(x.w).toFixed(2)}</b></div>)}<div className="note">Only numeric columns with ≥80% numeric coverage enter this lightweight model. This avoids hidden categorical encoding assumptions.</div></>:<><p>No sufficiently usable historical conversion label was available, so LeadRank intentionally did <b>not</b> manufacture a probability model.</p><div className="rule">Commercial value signal</div><div className="rule">Engagement / visit signal</div><div className="rule">Recency / days since activity</div><div className="rule">Decision-maker title cue</div><div className="rule">Lead-source cue + profile completeness</div><div className="note">Use this as a review-order heuristic, not as proof of intent.</div></>}
        </aside>
      </section>
      <section className="panel honesty"><div><span className="eyebrow">CONFIDENCE & HONESTY</span><h3>What this product can legitimately tell you</h3></div><div className="honestyGrid"><div><b>Known</b><span>Uploaded fields, recency, lead values, historical outcomes.</span></div><div><b>Estimated</b><span>Model propensity score and holdout ROC-AUC when labels are valid.</span></div><div><b>Heuristic</b><span>Fallback triage score when no trainable labels exist.</span></div><div><b>Not claimed</b><span>Incremental revenue, causal conversion lift, or “hot intent” from unlabeled data.</span></div></div></section>
    </>}
    {selected&&<div className="drawerShade" onClick={()=>setSelected(null)}><aside className="drawer" onClick={e=>e.stopPropagation()}><button className="close" onClick={()=>setSelected(null)}>×</button><span className="eyebrow">LEAD #{selected.rank}</span><h2>{fmt(selected.lead.company??selected.lead.contact_name??selected.lead.lead_id)}</h2><div className="bigScore">{selected.score.toFixed(1)}<span>/100</span></div><small className={selected.confidence==="model"?"good":"amber"}>{selected.confidence==="model"?"MODEL ESTIMATE":"HEURISTIC TRIAGE"}</small><h4>Top reasons</h4>{selected.reasons.map(r=><div className="reason" key={r}>↳ {r}</div>)}<h4>Source evidence</h4><div className="facts">{Object.entries(selected.lead).slice(0,16).map(([k,v])=><div key={k}><span>{k}</span><b>{fmt(v)}</b></div>)}</div></aside></div>}
    <footer><b>LeadRank AI</b><span>Privacy-first · Explainable · Decision support, not sales certainty</span></footer>
  </main>
}
