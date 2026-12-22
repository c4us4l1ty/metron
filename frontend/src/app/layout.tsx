import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/app-shell";

export const metadata: Metadata = {
  title: "Metron — observation studio",
  description:
    "Hand Metron a video or a dataset — spectrum, growth curve, light curve, sensor log — and read evidence-backed measurements with uncertainties, real graphs, and an honest line between what the data proves and what it only suggests.",
  icons: {
    icon: [{ url: "/icon.png", type: "image/png", sizes: "180x180" }],
    apple: [{ url: "/icon.png", type: "image/png", sizes: "180x180" }],
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body className="min-h-screen">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
