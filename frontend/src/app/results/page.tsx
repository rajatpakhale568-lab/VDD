"use client";

import { FormEvent, Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import Nav from "@/components/Nav";
import { API_URL, api, tokenHeaders } from "@/lib/api";

type Damage = {
  damage_type: string;
  part: string | null;
  severity: string | null;
  confidence: number;
  bbox?: number[] | null;
  area_ratio: number;
  image_index?: number;
};

type Cost = {
  parts_cost: number;
  labour_cost: number;
  paint_cost: number;
  gst: number;
  total: number;
  total_min: number;
  total_max: number;
  decision?: string;
  breakdown: Array<{
    part: string;
    damage_type: string;
    severity: string;
    decision?: string;
    total: number;
  }>;
  disclaimer: string;
  pipeline_status?: string;
  warnings?: string[];
};

type Assessment = {
  id: number;
  status: string;
  vehicle: { make: string; model: string; year: number } | null;
  detections: Damage[];
  cost: Cost | null;
  images: string[];
  feedback?: string | null;
};

function ResultsContent() {
  const searchParams = useSearchParams();
  const idParam = searchParams.get("id");

  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [loading, setLoading] = useState<boolean>(Boolean(idParam));
  const [loadError, setLoadError] = useState("");
  const [activeImageIdx, setActiveImageIdx] = useState(0);
  const [showBoxes, setShowBoxes] = useState(true);
  const [imgDims, setImgDims] = useState<{ w: number; h: number } | null>(null);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [feedbackComment, setFeedbackComment] = useState("");
  const [feedbackStatus, setFeedbackStatus] = useState("");

  useEffect(() => {
    let active = true;
    const storedRaw = sessionStorage.getItem("vdd_assessment");
    const stored: Assessment | null = storedRaw ? JSON.parse(storedRaw) : null;

    if (idParam) {
      setLoading(true);
      api<Assessment>(`/assessments/${idParam}`)
        .then((data) => {
          if (!active) return;
          setAssessment(data);
          sessionStorage.setItem("vdd_assessment", JSON.stringify(data));
          setLoadError("");
        })
        .catch((err) => {
          if (!active) return;
          if (stored && String(stored.id) === idParam) {
            setAssessment(stored);
          } else {
            setLoadError(err instanceof Error ? err.message : "Failed to load assessment");
          }
        })
        .finally(() => {
          if (active) setLoading(false);
        });
    } else if (stored) {
      setAssessment(stored);
      setLoading(false);
    } else {
      setLoading(false);
    }

    return () => {
      active = false;
    };
  }, [idParam]);

  async function handleDownloadPdf() {
    if (!assessment) return;
    setDownloadingPdf(true);
    try {
      const response = await fetch(`${API_URL}/assessments/${assessment.id}/report`, {
        headers: tokenHeaders(),
      });
      if (!response.ok) {
        throw new Error("Could not download PDF report");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `vdd-assessment-${assessment.id}.pdf`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "PDF download failed");
    } finally {
      setDownloadingPdf(false);
    }
  }

  async function handleFeedback(accurate: boolean, event?: FormEvent) {
    if (event) event.preventDefault();
    if (!assessment) return;
    try {
      const form = new FormData();
      form.append("accurate", String(accurate));
      if (feedbackComment.trim()) {
        form.append("comment", feedbackComment.trim());
      }
      const res = await fetch(`${API_URL}/assessments/${assessment.id}/feedback`, {
        method: "POST",
        headers: tokenHeaders(),
        body: form,
      });
      if (!res.ok) throw new Error("Could not save feedback");
      const data = await res.json();
      setAssessment({ ...assessment, feedback: data.feedback });
      setFeedbackStatus("Feedback saved. Thank you!");
    } catch (err) {
      setFeedbackStatus(err instanceof Error ? err.message : "Failed to submit feedback");
    }
  }

  if (loading) {
    return (
      <section className="pageShell">
        <p>Loading assessment...</p>
      </section>
    );
  }

  if (!assessment) {
    return (
      <section className="pageShell">
        {loadError ? <p className="error">{loadError}</p> : <p>No assessment selected.</p>}
      </section>
    );
  }

  const cost = assessment.cost;
  const activeImage = assessment.images[activeImageIdx];
  const activeSrc = activeImage
    ? activeImage.startsWith("http")
      ? activeImage
      : `${API_URL}${activeImage.startsWith("/") ? activeImage : `/${activeImage}`}`
    : null;

  const visibleDetections = assessment.detections.filter(
    (d) => d.image_index === undefined || d.image_index === activeImageIdx
  );

  return (
    <section className="pageShell">
      <div className="resultHeader">
        <div>
          <span className="eyebrow">Assessment #{assessment.id}</span>
          <h1>
            {assessment.vehicle
              ? `${assessment.vehicle.make} ${assessment.vehicle.model} (${assessment.vehicle.year})`
              : "Vehicle"}
          </h1>
        </div>
        <div className="headerActions">
          <button
            className="button secondary"
            type="button"
            onClick={() => setShowBoxes((v) => !v)}
          >
            {showBoxes ? "Hide Boxes" : "Show Boxes"}
          </button>
          <button
            className="button primary"
            type="button"
            disabled={downloadingPdf}
            onClick={handleDownloadPdf}
          >
            {downloadingPdf ? "Generating PDF..." : "Download PDF"}
          </button>
        </div>
      </div>

      {loadError && <p className="error">{loadError}</p>}

      <div className="resultGrid">
        <section className="imagePanel">
          {activeSrc ? (
            <div className="imageViewport">
              <img
                src={activeSrc}
                alt={`Vehicle assessment ${assessment.id}`}
                onLoad={(e) => {
                  const target = e.currentTarget;
                  setImgDims({ w: target.naturalWidth, h: target.naturalHeight });
                }}
              />
              {showBoxes &&
                imgDims &&
                visibleDetections.map((damage, idx) => {
                  if (!damage.bbox || damage.bbox.length !== 4) return null;
                  const [x1, y1, x2, y2] = damage.bbox;
                  const leftPct = (x1 / imgDims.w) * 100;
                  const topPct = (y1 / imgDims.h) * 100;
                  const widthPct = ((x2 - x1) / imgDims.w) * 100;
                  const heightPct = ((y2 - y1) / imgDims.h) * 100;
                  const sevClass = damage.severity || "moderate";
                  return (
                    <div
                      key={idx}
                      className={`bboxOverlay ${sevClass}`}
                      style={{
                        left: `${leftPct}%`,
                        top: `${topPct}%`,
                        width: `${widthPct}%`,
                        height: `${heightPct}%`,
                      }}
                    >
                      <span>
                        {damage.damage_type.replace("_", " ")} · {(damage.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  );
                })}
            </div>
          ) : (
            <div className="resultPlaceholder">No preview image available</div>
          )}

          {assessment.images.length > 1 && (
            <div className="imageTabs">
              {assessment.images.map((_, idx) => (
                <button
                  key={idx}
                  type="button"
                  className={idx === activeImageIdx ? "tabActive" : ""}
                  onClick={() => setActiveImageIdx(idx)}
                >
                  Photo {idx + 1}
                </button>
              ))}
            </div>
          )}
        </section>

        <aside className="damagePanel">
          <h2>
            Detected damage <span>{assessment.detections.length}</span>
          </h2>
          {assessment.detections.map((damage, index) => (
            <div className="damageRow" key={index}>
              <span className="severityDot" />
              <div>
                <b>{damage.damage_type.replace("_", " ")}</b>
                <small>
                  {damage.part || "Part detected"} · {(damage.confidence * 100).toFixed(0)}% confidence
                </small>
              </div>
              <span className={`badge ${damage.severity || "moderate"}`}>
                {damage.severity || "moderate"}
              </span>
            </div>
          ))}
          {!assessment.detections.length && (
            <p className="emptyState">No damage detections returned by the model.</p>
          )}
        </aside>
      </div>

      {cost && (
        <section className="costGrid">
          <div className="costCard">
            <span className="eyebrow">
              Estimated repair cost {cost.decision ? `(${cost.decision})` : ""}
            </span>
            <h2>₹{cost.total.toLocaleString("en-IN")}</h2>
            <p>
              Range: ₹{cost.total_min.toLocaleString("en-IN")} – ₹{cost.total_max.toLocaleString("en-IN")}
            </p>
          </div>
          <div className="breakdownCard">
            <h3>Cost breakdown</h3>
            {[
              ["Parts", cost.parts_cost],
              ["Labour", cost.labour_cost],
              ["Paint", cost.paint_cost],
              ["GST (18%)", cost.gst],
            ].map(([label, value]) => (
              <div className="costLine" key={label as string}>
                <span>{label}</span>
                <b>₹{Number(value).toLocaleString("en-IN")}</b>
              </div>
            ))}
          </div>
        </section>
      )}

      {cost && <p className="disclaimer">{cost.disclaimer}</p>}
      {cost?.warnings?.length ? (
        <p className="error">
          {cost.warnings.join(" ")} Cost shown as ₹0 because no trained damage detections were available.
        </p>
      ) : null}

      <section className="feedbackCard">
        <div>
          <h3>Was this estimate accurate?</h3>
          <p>
            {assessment.feedback
              ? `Recorded: ${assessment.feedback}`
              : "Help us calibrate local garage pricing."}
          </p>
        </div>
        <div className="feedbackControls">
          <input
            type="text"
            placeholder="Optional comment (e.g. local quote amount)"
            value={feedbackComment}
            onChange={(e) => setFeedbackComment(e.target.value)}
          />
          <button className="button secondary" type="button" onClick={() => handleFeedback(true)}>
            Accurate
          </button>
          <button className="button secondary" type="button" onClick={() => handleFeedback(false)}>
            Needs Adjustment
          </button>
        </div>
        {feedbackStatus && <small className="feedbackNote">{feedbackStatus}</small>}
      </section>
    </section>
  );
}

export default function ResultsPage() {
  return (
    <main>
      <Nav />
      <Suspense fallback={<section className="pageShell"><p>Loading results...</p></section>}>
        <ResultsContent />
      </Suspense>
    </main>
  );
}
