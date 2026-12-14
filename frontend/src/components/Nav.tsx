"use client";

import Link from "next/link";

export default function Nav() {
  return (
    <nav className="nav">
      <Link className="brand" href="/"><span className="brandMark">V</span> VDD</Link>
      <div className="navLinks">
        <Link href="/dashboard">Dashboard</Link>
        <Link href="/upload" className="navCta">New Assessment</Link>
      </div>
    </nav>
  );
}
