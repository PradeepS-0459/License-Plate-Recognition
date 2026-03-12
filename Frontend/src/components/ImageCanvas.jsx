"use client";

import { useRef, useEffect, useState, useCallback } from "react";
import { motion } from "framer-motion";

export default function ImageCanvas({ imageSrc, detections = [] }) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [naturalSize, setNaturalSize] = useState({ w: 0, h: 0 });

  const drawDetections = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !imgLoaded) return;

    const displayW = img.clientWidth;
    const displayH = img.clientHeight;

    // Set canvas to match displayed image size
    canvas.width = displayW;
    canvas.height = displayH;

    const scaleX = displayW / naturalSize.w;
    const scaleY = displayH / naturalSize.h;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, displayW, displayH);

    detections.forEach((det) => {
      const [x1, y1, x2, y2] = det.bbox;
      const sx = x1 * scaleX;
      const sy = y1 * scaleY;
      const sw = (x2 - x1) * scaleX;
      const sh = (y2 - y1) * scaleY;

      // Semi-transparent green fill
      ctx.fillStyle = "rgba(16, 185, 129, 0.12)";
      ctx.fillRect(sx, sy, sw, sh);

      // Glowing green border
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = "#10b981";
      ctx.shadowBlur = 8;
      ctx.strokeRect(sx, sy, sw, sh);
      ctx.shadowBlur = 0;

      // Label background
      const confidence = (det.confidence * 100).toFixed(0);
      const label = det.text
        ? `${det.text}  ${confidence}%`
        : `Plate  ${confidence}%`;

      const fontSize = Math.max(12, Math.min(16, displayW / 50));
      ctx.font = `600 ${fontSize}px 'JetBrains Mono', monospace`;

      const metrics = ctx.measureText(label);
      const labelH = fontSize + 10;
      const labelW = metrics.width + 16;
      const labelX = sx;
      const labelY = sy - labelH - 4;

      // Pill background
      const finalLabelY = labelY < 0 ? sy + sh + 4 : labelY;
      ctx.fillStyle = "rgba(0, 0, 0, 0.8)";
      roundRect(ctx, labelX, finalLabelY, labelW, labelH, 6);
      ctx.fill();

      // Border on pill
      ctx.strokeStyle = "rgba(16, 185, 129, 0.5)";
      ctx.lineWidth = 1;
      roundRect(ctx, labelX, finalLabelY, labelW, labelH, 6);
      ctx.stroke();

      // Text
      ctx.fillStyle = "#10b981";
      ctx.fillText(label, labelX + 8, finalLabelY + fontSize + 2);
    });
  }, [detections, imgLoaded, naturalSize]);

  // Redraw on detections change or resize
  useEffect(() => {
    drawDetections();
  }, [drawDetections]);

  useEffect(() => {
    const observer = new ResizeObserver(() => {
      drawDetections();
    });
    const container = containerRef.current;
    if (container) observer.observe(container);
    return () => observer.disconnect();
  }, [drawDetections]);

  const handleImgLoad = () => {
    const img = imgRef.current;
    if (img) {
      setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
      setImgLoaded(true);
    }
  };

  return (
    <motion.div
      ref={containerRef}
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="relative w-full rounded-xl overflow-hidden glass"
    >
      {/* Scanning animation overlay */}
      {detections.length === 0 && imgLoaded && (
        <div className="absolute inset-0 z-10 pointer-events-none overflow-hidden rounded-xl">
          <div
            className="absolute left-0 w-full h-0.5 bg-gradient-to-r from-transparent via-emerald-400 to-transparent animate-scan-line"
            style={{ boxShadow: "0 0 20px rgba(16, 185, 129, 0.6)" }}
          />
        </div>
      )}

      <img
        ref={imgRef}
        src={imageSrc}
        alt="Uploaded image for plate detection"
        onLoad={handleImgLoad}
        className="w-full h-auto block"
        draggable={false}
      />

      <canvas
        ref={canvasRef}
        className="absolute top-0 left-0 w-full h-full pointer-events-none"
      />
    </motion.div>
  );
}

// Helper: draw a rounded rectangle path
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}
