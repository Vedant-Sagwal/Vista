import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VISTA — Video Intelligence, Segmentation & Tracking",
  description:
    "Local-first Apple Silicon video segmentation, memory-augmented object tracking, and relative 3D trajectory workspace.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#0b0d10] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
