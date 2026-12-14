"use client";

import { useEffect, useState } from "react";
import Nav from "@/components/Nav";
import { api } from "@/lib/api";

export default function AdminPage() {
  const [stats, setStats] = useState<Record<string, number> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<Record<string, number>>("/admin/stats").then(setStats).catch((err) => setError(err.message));
  }, []);

  return <main><Nav /><section className="pageShell"><div className="pageHeading"><span className="eyebrow">Operations</span><h1>Admin console</h1></div>{error && <p className="error">{error}</p>}<div className="statsRow">{stats && Object.entries(stats).map(([label, value]) => <article key={label}><span>{label.replaceAll("_", " ")}</span><b>{value}</b></article>)}</div></section></main>;
}
