// app/layout.tsx
import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

// Geist Sans for everything; Geist Mono for technical/data elements.
// These are Vercel's own fonts, bundled with Next.js — the authentic choice,
// and exposed as CSS variables so we can apply them in globals.css.
const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});
const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "RAG Document Q&A",
  description: "Ask questions about a PDF, answered locally with citations.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      {/* Browser extensions routinely mutate <body> before React hydrates
          (this one injects style="isolation:isolate"). React compares the
          live DOM against its own output and reports a mismatch that no
          change to this component can prevent. suppressHydrationWarning
          applies to THIS element only — its own attributes and text, not
          its children — so genuine mismatches inside the app still warn. */}
      <body
        className={`${geistSans.variable} ${geistMono.variable}`}
        suppressHydrationWarning
      >
        {children}
      </body>
    </html>
  );
}