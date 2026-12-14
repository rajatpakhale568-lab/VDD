import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VDD — Vehicle Damage Detection",
  description: "AI-assisted vehicle damage detection and repair cost estimates",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
