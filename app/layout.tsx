import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "./globals.css";

export const metadata: Metadata = {
  title: "Lakeside Meadow • Interactive 3D World",
  description:
    "An interactive WebGL2 lakeside meadow with dynamic weather, day/night sky cycles, grass physics, and spatial ambient audio.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${GeistSans.variable} ${GeistMono.variable} dark`}
      suppressHydrationWarning
    >
      <body className="h-[100dvh] w-screen overflow-hidden antialiased select-none">
        {children}
      </body>
    </html>
  );
}
