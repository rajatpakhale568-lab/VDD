"use client";

import { useEffect, useState } from "react";
import Nav from "@/components/Nav";
import { api } from "@/lib/api";

type PartItem = {
  id: number;
  make: string;
  model: string;
  part_name: string;
  price: number;
  replace_or_repair: "repair" | "replace";
};

export default function AdminPage() {
  const [stats, setStats] = useState<Record<string, number> | null>(null);
  const [parts, setParts] = useState<PartItem[]>([]);
  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");

  useEffect(() => {
    Promise.all([
      api<Record<string, number>>("/admin/stats"),
      api<PartItem[]>("/admin/parts"),
    ])
      .then(([statsData, partsData]) => {
        setStats(statsData);
        setParts(partsData);
      })
      .catch((err) => setError(err.message));
  }, []);

  async function savePart(part: PartItem) {
    setStatusMsg("");
    try {
      const updated = await api<PartItem>(`/admin/parts/${part.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          price: Number(part.price),
          replace_or_repair: part.replace_or_repair,
        }),
      });
      setParts((prev) => prev.map((row) => (row.id === updated.id ? updated : row)));
      setStatusMsg(`Updated ${updated.part_name} price to ₹${updated.price.toLocaleString("en-IN")}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update part");
    }
  }

  return (
    <main>
      <Nav />
      <section className="pageShell">
        <div className="pageHeading">
          <span className="eyebrow">Operations</span>
          <h1>Admin console</h1>
        </div>
        {error && <p className="error">{error}</p>}
        {statusMsg && <p className="successNote">{statusMsg}</p>}

        <div className="statsRow">
          {stats &&
            Object.entries(stats).map(([label, value]) => (
              <article key={label}>
                <span>{label.replaceAll("_", " ")}</span>
                <b>{value}</b>
              </article>
            ))}
        </div>

        {parts.length > 0 && (
          <section className="tableCard">
            <table>
              <thead>
                <tr>
                  <th>Make</th>
                  <th>Model</th>
                  <th>Part</th>
                  <th>Base Price (INR)</th>
                  <th>Default Action</th>
                  <th>Save</th>
                </tr>
              </thead>
              <tbody>
                {parts.map((part) => (
                  <tr key={part.id}>
                    <td>{part.make}</td>
                    <td>{part.model}</td>
                    <td style={{ textTransform: "capitalize" }}>{part.part_name}</td>
                    <td>
                      <input
                        className="inlineInput"
                        type="number"
                        min="1"
                        value={part.price}
                        onChange={(e) => {
                          const val = Number(e.target.value);
                          setParts((prev) =>
                            prev.map((row) => (row.id === part.id ? { ...row, price: val } : row))
                          );
                        }}
                      />
                    </td>
                    <td>
                      <select
                        className="inlineInput"
                        value={part.replace_or_repair}
                        onChange={(e) => {
                          const val = e.target.value as "repair" | "replace";
                          setParts((prev) =>
                            prev.map((row) =>
                              row.id === part.id ? { ...row, replace_or_repair: val } : row
                            )
                          );
                        }}
                      >
                        <option value="repair">repair</option>
                        <option value="replace">replace</option>
                      </select>
                    </td>
                    <td>
                      <button
                        className="button secondary"
                        type="button"
                        onClick={() => savePart(part)}
                      >
                        Save
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </section>
    </main>
  );
}
