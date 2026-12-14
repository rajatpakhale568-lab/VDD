import Link from "next/link";
import Nav from "@/components/Nav";

const features = [
  ["01", "Damage Detection", "AI identifies scratches, dents, cracks, glass damage and broken lamps."],
  ["02", "Severity Analysis", "Rules and machine vision classify damage as minor, moderate or severe."],
  ["03", "Cost Estimate", "Transparent INR estimates with parts, labour, paint and GST breakdown."],
];

export default function Home() {
  return (
    <main>
      <Nav />
      <section className="hero">
        <div className="heroCopy">
          <span className="eyebrow">AI-powered vehicle assessment</span>
          <h1>Know the damage.<br /><em>Know the cost.</em></h1>
          <p>Upload vehicle photos and receive an explainable damage and repair estimate in seconds.</p>
          <div className="actions">
            <Link href="/upload" className="button primary">Start Assessment</Link>
            <Link href="/dashboard" className="button secondary">View Dashboard</Link>
          </div>
          <div className="trustRow"><span>Fast analysis</span><span>INR estimates</span><span>PDF reports</span></div>
        </div>
        <div className="heroVisual" aria-label="Vehicle assessment preview">
          <div className="scanFrame">
            <div className="carSilhouette">VDD</div>
            <span className="pin pinOne">Dent</span>
            <span className="pin pinTwo">Scratch</span>
          </div>
        </div>
      </section>
      <section className="featureSection">
        <p className="sectionLabel">HOW IT WORKS</p>
        <div className="featureGrid">
          {features.map(([step, title, text]) => (
            <article className="featureCard" key={title}>
              <span>{step}</span><h2>{title}</h2><p>{text}</p>
            </article>
          ))}
        </div>
      </section>
      <footer><b>VDD</b><span>Vehicle Damage Detection</span><span>AI estimates are not official insurance quotes.</span></footer>
    </main>
  );
}
