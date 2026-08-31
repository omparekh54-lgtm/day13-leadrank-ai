export type Lead = Record<string, string | number | boolean | null>;
export type RankedLead = { lead: Lead; score: number; reasons: string[]; confidence: "model" | "heuristic"; rank?: number };

export function parseCSV(text: string): Lead[] {
  const rows: string[][] = [];
  let row: string[] = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i], n = text[i + 1];
    if (c === '"' && q && n === '"') { cell += '"'; i++; }
    else if (c === '"') q = !q;
    else if (c === ',' && !q) { row.push(cell.trim()); cell = ""; }
    else if ((c === '\n' || c === '\r') && !q) {
      if (c === '\r' && n === '\n') i++;
      row.push(cell.trim()); cell = "";
      if (row.some(v => v !== "")) rows.push(row);
      row = [];
    } else cell += c;
  }
  if (cell.length || row.length) { row.push(cell.trim()); if (row.some(v => v !== "")) rows.push(row); }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h, i) => h || `column_${i + 1}`);
  return rows.slice(1).map(r => Object.fromEntries(headers.map((h, i) => [h, coerce(r[i] ?? "")]))) as Lead[];
}

function coerce(v: string): string | number | boolean | null {
  const t = v.trim();
  if (!t) return null;
  if (/^(true|false)$/i.test(t)) return t.toLowerCase() === "true";
  if (/^-?\d+(\.\d+)?$/.test(t)) return Number(t);
  return t;
}

export function detectLabelColumn(rows: Lead[]): string | null {
  if (!rows.length) return null;
  const keys = Object.keys(rows[0]);
  const preferred = ["converted", "won", "is_converted", "outcome", "closed_won", "purchased"];
  return keys.find(k => preferred.includes(k.toLowerCase())) ?? null;
}

export function toBinary(v: unknown): number | null {
  if (v === 1 || v === true) return 1;
  if (v === 0 || v === false) return 0;
  if (typeof v !== "string") return null;
  const s = v.toLowerCase().trim();
  if (["1","yes","true","won","converted","closed won","purchase","purchased"].includes(s)) return 1;
  if (["0","no","false","lost","not converted","closed lost","none"].includes(s)) return 0;
  return null;
}

function sigmoid(z: number) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))); }

export type NumericModel = { label: string; features: string[]; mean: number[]; std: number[]; weights: number[]; bias: number; auc: number; nTrain: number; nTest: number };

export function trainNumericLogistic(rows: Lead[], label: string): NumericModel | null {
  const valid = rows.map(r => ({ r, y: toBinary(r[label]) })).filter(x => x.y !== null) as {r:Lead;y:number}[];
  if (valid.length < 30 || new Set(valid.map(x => x.y)).size < 2) return null;
  const candidate = Object.keys(valid[0].r).filter(k => k !== label).filter(k => valid.filter(x => typeof x.r[k] === "number").length >= valid.length * 0.8);
  if (!candidate.length) return null;
  const shuffled = valid.slice().sort((a,b) => stableHash(JSON.stringify(a.r)) - stableHash(JSON.stringify(b.r)));
  const split = Math.max(20, Math.floor(shuffled.length * 0.8));
  const train = shuffled.slice(0, split), test = shuffled.slice(split);
  const mean = candidate.map(k => avg(train.map(x => Number(x.r[k] ?? 0))));
  const std = candidate.map((k,j) => Math.max(1e-9, Math.sqrt(avg(train.map(x => (Number(x.r[k] ?? 0)-mean[j])**2)))));
  const X = train.map(x => candidate.map((k,j) => (Number(x.r[k] ?? mean[j]) - mean[j]) / std[j]));
  const y = train.map(x => x.y);
  let w = new Array(candidate.length).fill(0), b = Math.log((avg(y)+0.01)/(1-avg(y)+0.01));
  const lr = 0.08, l2 = 0.01;
  for (let it=0; it<1200; it++) {
    const gw = new Array(w.length).fill(0); let gb = 0;
    for (let i=0;i<X.length;i++) {
      const p = sigmoid(dot(w,X[i])+b), e = p-y[i]; gb += e;
      for(let j=0;j<w.length;j++) gw[j] += e*X[i][j];
    }
    for(let j=0;j<w.length;j++) { gw[j] = gw[j]/X.length + l2*w[j]; w[j] -= lr*gw[j]; }
    b -= lr*gb/X.length;
  }
  const scored = test.map(x => ({ y:x.y, p: sigmoid(dot(w,candidate.map((k,j)=>(Number(x.r[k] ?? mean[j])-mean[j])/std[j]))+b) }));
  return {label,features:candidate,mean,std,weights:w,bias:b,auc: rocAuc(scored),nTrain:train.length,nTest:test.length};
}

export function scoreModel(model: NumericModel, lead: Lead): RankedLead {
  const xs = model.features.map((k,j) => (Number(lead[k] ?? model.mean[j])-model.mean[j])/model.std[j]);
  const p = sigmoid(dot(model.weights,xs)+model.bias);
  const impacts = model.features.map((k,j) => ({k,v:model.weights[j]*xs[j]})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v)).slice(0,3);
  return { lead, score:p*100, confidence:"model", reasons: impacts.map(x => `${x.k} ${x.v >= 0 ? "raises" : "lowers"} propensity`) };
}

export function heuristicScore(lead: Lead): RankedLead {
  let score = 35; const reasons:string[]=[];
  const get = (names:string[]) => names.map(n => Object.keys(lead).find(k=>k.toLowerCase()===n)).find(Boolean);
  const budgetK = get(["budget","deal_value","estimated_value","value"]);
  const visitsK = get(["visits","website_visits","sessions","engagement"]);
  const ageK = get(["days_since_activity","days_since_last_activity","lead_age_days"]);
  const titleK = get(["job_title","title","role"]);
  const sourceK = get(["source","lead_source","channel"]);
  if (budgetK && typeof lead[budgetK] === "number") { const v=Number(lead[budgetK]); const add=Math.min(22, Math.log10(Math.max(v,1))*4); score+=add; reasons.push(`commercial value signal +${add.toFixed(0)}`); }
  if (visitsK && typeof lead[visitsK] === "number") { const v=Number(lead[visitsK]); const add=Math.min(18, Math.sqrt(Math.max(v,0))*3); score+=add; reasons.push(`engagement signal +${add.toFixed(0)}`); }
  if (ageK && typeof lead[ageK] === "number") { const d=Number(lead[ageK]); const add=Math.max(-18, 15-d*0.7); score+=add; reasons.push(d<=7 ? "recent activity" : "older activity reduces urgency"); }
  if (titleK && typeof lead[titleK] === "string" && /(founder|owner|chief|ceo|cto|cfo|vp|director|head)/i.test(String(lead[titleK]))) { score+=10; reasons.push("senior/decision-maker title heuristic"); }
  if (sourceK && typeof lead[sourceK] === "string" && /(referral|demo|inbound|partner)/i.test(String(lead[sourceK]))) { score+=7; reasons.push("higher-intent source heuristic"); }
  const completeness = Object.values(lead).filter(v=>v!==null && v!=="").length / Math.max(1,Object.keys(lead).length);
  score += (completeness-0.5)*12; reasons.push(`${Math.round(completeness*100)}% profile completeness`);
  return { lead, score: Math.max(0,Math.min(100,score)), confidence:"heuristic", reasons: reasons.slice(0,4) };
}

export function rankLeads(rows: Lead[], model?: NumericModel | null): RankedLead[] {
  return rows.map(r => model ? scoreModel(model,r) : heuristicScore(r)).sort((a,b)=>b.score-a.score).map((x,i)=>({...x,rank:i+1}));
}

export function rocAuc(points: {y:number;p:number}[]) {
  const pos = points.filter(x=>x.y===1), neg=points.filter(x=>x.y===0);
  if (!pos.length || !neg.length) return 0.5;
  let wins=0;
  for(const a of pos) for(const b of neg) wins += a.p>b.p?1:a.p===b.p?0.5:0;
  return wins/(pos.length*neg.length);
}
const avg=(a:number[])=>a.reduce((s,v)=>s+v,0)/Math.max(1,a.length);
const dot=(a:number[],b:number[])=>a.reduce((s,v,i)=>s+v*b[i],0);
const stableHash=(s:string)=>{let h=2166136261; for(let i=0;i<s.length;i++){h^=s.charCodeAt(i); h=Math.imul(h,16777619);} return h>>>0;};

export function exportRankedCSV(items: RankedLead[]) {
  if (!items.length) return "";
  const keys = Object.keys(items[0].lead);
  const esc=(v:unknown)=>{const s=String(v??""); return /[",\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;};
  return [ ["rank","lead_score","score_type","top_reasons",...keys].join(","), ...items.map(x => [x.rank, x.score.toFixed(1), x.confidence, x.reasons.join(" | "), ...keys.map(k=>x.lead[k])].map(esc).join(",")) ].join("\n");
}
