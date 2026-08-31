import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LeadRank AI — Evidence-aware lead prioritization",
  description: "Rank CRM leads with trained propensity models when labels exist, or transparent heuristic triage when they do not."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
