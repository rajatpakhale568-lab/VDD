"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import Nav from "@/components/Nav";
import { api } from "@/lib/api";

type Assessment = { id: number; status: string; vehicle: { make: string; model: string; year: number } | null; cost: { total: number } | null; created_at: string };

export default function DashboardPage() {
  const [assessments, setAssessments] = useState<Assessment[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    api<Assessment[]>("/assessments").then(setAssessments).catch((err) => setError(err.message));
  }, []);

  return (
    <main><Nav /><section className="pageShell">
      <div className="pageHeading split"><div><span className="eyebrow">Assessment history</span><h1>Dashboard</h1></div><Link className="button primary" href="/upload">New assessment</Link></div>
      {error && <p className="error">{error}. <Link href="/login">Sign in</Link></p>}
      <div className="statsRow"><article><span>Total assessments</span><b>{assessments.length}</b></article><article><span>Completed</span><b>{assessments.filter((item) => item.status === "completed").length}</b></article><article><span>Latest estimate</span><b>₹{assessments[0]?.cost?.total.toLocaleString("en-IN") || "0"}</b></article></div>
      <div className="tableCard"><table><thead><tr><th>ID</th><th>Vehicle</th><th>Status</th><th>Estimate</th><th>Date</th></tr></thead><tbody>{assessments.map((item) => <tr key={item.id}><td>#{item.id}</td><td>{item.vehicle ? `${item.vehicle.make} ${item.vehicle.model}` : "—"}</td><td><span className={`status ${item.status}`}>{item.status}</span></td><td>{item.cost ? `₹${item.cost.total.toLocaleString("en-IN")}` : "—"}</td><td>{new Date(item.created_at).toLocaleDateString("en-IN")}</td></tr>)}</tbody></table>{!assessments.length && !error && <p className="emptyState">No assessments yet.</p>}</div>
    </section></main>
  );
}
