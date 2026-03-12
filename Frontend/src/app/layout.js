import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  display: "swap",
});

export const metadata = {
  title: "PlateVision AI — License Plate Recognition",
  description:
    "AI-powered license plate detection and OCR using YOLOv8 and EasyOCR. Upload images or videos for instant plate recognition.",
  keywords: ["license plate", "ANPR", "ALPR", "YOLOv8", "OCR", "AI"],
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-screen bg-slate-950 text-slate-200 antialiased">
        {children}
      </body>
    </html>
  );
}
