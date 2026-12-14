"use client";

import { FormEvent, useState } from "react";
import { useEffect } from "react";
import { useRouter } from "next/navigation";
import Nav from "@/components/Nav";
import { API_URL, tokenHeaders } from "@/lib/api";

export default function UploadPage() {
  const router = useRouter();
  const [files, setFiles] = useState<File[]>([]);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!localStorage.getItem("vdd_access")) {
      router.replace("/login");
    }
  }, [router]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!files.length) {
      setError("Select at least one vehicle photo.");
      return;
    }
    const form = new FormData(event.currentTarget as HTMLFormElement);
    files.forEach((file) => form.append("files", file));
    setProgress(25);
    setError("");
    try {
      const response = await fetch(`${API_URL}/assessments`, {
        method: "POST",
        headers: tokenHeaders(),
        body: form,
      });
      setProgress(75);
      if (!response.ok) {
        const body = await response.json();
        if (response.status === 401) {
          localStorage.removeItem("vdd_access");
          router.replace("/login");
          return;
        }
        throw new Error(body.detail || "Assessment failed");
      }
      const result = await response.json();
      sessionStorage.setItem("vdd_assessment", JSON.stringify(result));
      setProgress(100);
      router.push(`/results?id=${result.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Assessment failed");
      setProgress(0);
    }
  }

  return (
    <main>
      <Nav />
      <section className="pageShell">
        <div className="pageHeading"><span className="eyebrow">New assessment</span><h1>Upload vehicle photos</h1></div>
        <form className="uploadLayout" onSubmit={submit}>
          <section className="uploadZone">
            <input id="files" type="file" accept="image/jpeg,image/png,image/webp" multiple capture="environment" onChange={(e) => setFiles(Array.from(e.target.files || []))} />
            <label htmlFor="files"><span className="uploadIcon">+</span><b>{files.length ? `${files.length} image(s) selected` : "Drop or choose photos"}</b><small>JPEG, PNG or WebP · up to 10 MB each</small></label>
            {files.length > 0 && <div className="previewRow">{files.map((file) => <img key={file.name} src={URL.createObjectURL(file)} alt={file.name} />)}</div>}
          </section>
          <aside className="vehicleCard">
            <h2>Vehicle details</h2>
            <label>Make<input name="make" defaultValue="maruti" required /></label>
            <label>Model<input name="model" defaultValue="swift" required /></label>
            <label>Year<input name="year" type="number" min="1900" max="2100" defaultValue="2022" required /></label>
            <label>City tier<select name="city_tier"><option value="tier_1">Tier 1</option><option value="tier_2">Tier 2</option><option value="tier_3">Tier 3</option></select></label>
            {progress > 0 && <div className="progress"><span style={{ width: `${progress}%` }} /></div>}
            {error && <p className="error">{error}</p>}
            <button className="button primary" type="submit" disabled={progress > 0 && progress < 100}>Analyze damage</button>
          </aside>
        </form>
      </section>
    </main>
  );
}
