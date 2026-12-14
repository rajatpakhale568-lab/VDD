"use client";

import { useEffect, useState } from "react";
import Nav from "@/components/Nav";

type Damage = { damage_type: string; part: string | null; severity: string | null; confidence: number; area_ratio: number };
type Cost = { parts_cost: number; labour_cost: number; paint_cost: number; gst: number; total: number; total_min: number; total_max: number; breakdown: Array<{ part: string; damage_type: string; severity: string; total: number }>; disclaimer: string; pipeline_status?: string; warnings?: string[] };
type Assessment = { id: number; status: string; vehicle: { make: string; model: string; year: number } | null; detections: Damage[]; cost: Cost | null; images: string[] };

export default function ResultsPage() {
  const [assessment, setAssessment] = useState<Assessment | null>(null);

  useEffect(() => {
    const stored = sessionStorage.getItem("vdd_assessment");
    if (stored) setAssessment(JSON.parse(stored));
  }, []);

  if (!assessment) return <main><Nav /><section className="pageShell"><p>No assessment selected.</p></section></main>;

  const cost = assessment.cost;
  return (
    <main>
      <Nav />
      <section className="pageShell">
        <div className="resultHeader"><div><span className="eyebrow">Assessment #{assessment.id}</span><h1>{assessment.vehicle ? `${assessment.vehicle.make} ${assessment.vehicle.model}` : "Vehicle"}</h1></div><button className="button secondary" onClick={() => window.print()}>Print / PDF</button></div>
        <div className="resultGrid">
          <section className="imagePanel"><div className="resultPlaceholder">{assessment.images.length ? "Assessment image" : "No preview"}</div></section>
          <aside className="damagePanel">
            <h2>Detected damage <span>{assessment.detections.length}</span></h2>
            {assessment.detections.map((damage, index) => (
              <div className="damageRow" key={index}><span className="severityDot" /><div><b>{damage.damage_type.replace("_", " ")}</b><small>{damage.part || "Part detected"} · {(damage.confidence * 100).toFixed(0)}% confidence</small></div><span className={`badge ${damage.severity || "moderate"}`}>{damage.severity || "moderate"}</span></div>
            ))}
            {!assessment.detections.length && <p className="emptyState">No damage detections returned by the model.</p>}
          </aside>
        </div>
        {cost && (
          <section className="costGrid">
            <div className="costCard"><span className="eyebrow">Estimated repair cost</span><h2>₹{cost.total.toLocaleString("en-IN")}</h2><p>Range: ₹{cost.total_min.toLocaleString("en-IN")} – ₹{cost.total_max.toLocaleString("en-IN")}</p></div>
            <div className="breakdownCard"><h3>Cost breakdown</h3>{[["Parts", cost.parts_cost], ["Labour", cost.labour_cost], ["Paint", cost.paint_cost], ["GST (18%)", cost.gst]].map(([label, value]) => <div className="costLine" key={label as string}><span>{label}</span><b>₹{Number(value).toLocaleString("en-IN")}</b></div>)}</div>
          </section>
        )}
        {cost && <p className="disclaimer">{cost.disclaimer}</p>}
        {cost?.warnings?.length ? (
          <p className="error">
            {cost.warnings.join(" ")} Cost shown as ₹0 because no trained damage detections were available.
          </p>
        ) : null}
      </section>
    </main>
  );
}
