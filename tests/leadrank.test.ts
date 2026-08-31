import { describe, expect, it } from "vitest";
import { detectLabelColumn, exportRankedCSV, heuristicScore, parseCSV, rankLeads, rocAuc, toBinary, trainNumericLogistic } from "../lib/leadrank";

describe("LeadRank analytics", () => {
  it("parses quoted CSV", () => expect(parseCSV('name,note\nA,"hello, world"')[0].note).toBe("hello, world"));
  it("detects conversion label", () => expect(detectLabelColumn([{name:"A",converted:1}])).toBe("converted"));
  it("normalizes binary outcomes", () => { expect(toBinary("won")).toBe(1); expect(toBinary("lost")).toBe(0); });
  it("computes perfect auc", () => expect(rocAuc([{y:1,p:.9},{y:1,p:.8},{y:0,p:.2},{y:0,p:.1}])).toBe(1));
  it("ranks stronger heuristic lead first", () => {
    const ranked = rankLeads([{name:"cold",budget:1000,website_visits:1,days_since_activity:30},{name:"hot",budget:100000,website_visits:25,days_since_activity:1}]);
    expect(ranked[0].lead.name).toBe("hot");
  });
  it("trains logistic model when enough labels exist", () => {
    const rows = Array.from({length:80},(_,i)=>({visits:i+1,budget:(i+1)*100,converted:i>42?1:0}));
    const m = trainNumericLogistic(rows,"converted"); expect(m).not.toBeNull(); expect(m!.auc).toBeGreaterThan(.8);
  });
  it("exports operational ranked CSV", () => {
    const out=exportRankedCSV([{lead:{name:"A"},score:88,reasons:["x"],confidence:"heuristic",rank:1}]); expect(out).toContain("lead_score"); expect(out).toContain("88.0");
  });
  it("heuristic is explicitly bounded", () => { const s=heuristicScore({budget:999999999,website_visits:999,days_since_activity:0}); expect(s.score).toBeLessThanOrEqual(100); });
});
