"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import Nav from "@/components/Nav";
import { api } from "@/lib/api";

type Assessment = {
  id: number;
  status: string;
  vehicle: { make: string; model: string; year: number } | null;
  cost: { total: number } | null;
  created_at: string;
};

export default function DashboardPage() {
  const [assessments, setAssessments] = useState<Assessment[]>([]);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");

  useEffect(() => {
    api<Assessment[]>("/assessments")
      .then(setAssessments)
      .catch((err) => setError(err.message));
  }, []);

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    return assessments.filter((item) => {
      if (statusFilter !== "all" && item.status !== statusFilter) return false;
      if (!query) return true;
      const vehicleStr = item.vehicle
        ? `${item.vehicle.make} ${item.vehicle.model} ${item.vehicle.year}`.toLowerCase()
        : "";
      return vehicleStr.includes(query) || `#${item.id}`.includes(query);
    });
  }, [assessments, search, statusFilter]);

  return (
    <main>
      <Nav />
      <section className="pageShell">
        <div className="pageHeading split">
          <div>
            <span className="eyebrow">Assessment history</span>
            <h1>Dashboard</h1>
          </div>
          <Link className="button primary" href="/upload">
            New assessment
          </Link>
        </div>

        {error && (
          <p className="error">
            {error}. <Link href="/login">Sign in</Link>
          </p>
        )}

        <div className="statsRow">
          <article>
            <span>Total assessments</span>
            <b>{assessments.length}</b>
          </article>
          <article>
            <span>Completed</span>
            <b>{assessments.filter((item) => item.status === "completed").length}</b>
          </article>
          <article>
            <span>Latest estimate</span>
            <b>₹{assessments[0]?.cost?.total.toLocaleString("en-IN") || "0"}</b>
          </article>
        </div>

        <div className="filterBar">
          <input
            type="search"
            placeholder="Search by make, model, year, or #ID..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="all">All statuses</option>
            <option value="completed">Completed</option>
            <option value="processing">Processing</option>
            <option value="failed">Failed</option>
          </select>
        </div>

        <div className="tableCard">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Vehicle</th>
                <th>Status</th>
                <th>Estimate</th>
                <th>Date</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((item) => (
                <tr key={item.id}>
                  <td>#{item.id}</td>
                  <td>
                    {item.vehicle
                      ? `${item.vehicle.make} ${item.vehicle.model} (${item.vehicle.year})`
                      : "—"}
                  </td>
                  <td>
                    <span className={`status ${item.status}`}>{item.status}</span>
                  </td>
                  <td>{item.cost ? `₹${item.cost.total.toLocaleString("en-IN")}` : "—"}</td>
                  <td>{new Date(item.created_at).toLocaleDateString("en-IN")}</td>
                  <td>
                    <Link className="tableLink" href={`/results?id=${item.id}`}>
                      View Report
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {!filtered.length && !error && <p className="emptyState">No matching assessments.</p>}
        </div>
      </section>
    </main>
  );
}
