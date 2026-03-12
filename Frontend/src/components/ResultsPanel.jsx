"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { Copy, Check, ScanLine, ShieldCheck } from "lucide-react";

function ConfidenceBadge({ confidence }) {
  const pct = (confidence * 100).toFixed(0);
  const isHigh = confidence > 0.8;
  const isMed = confidence >= 0.6 && confidence <= 0.8;

  let colorClasses = "text-red-400 bg-red-500/10 border-red-500/30";
  if (isHigh)
    colorClasses = "text-emerald-400 bg-emerald-500/10 border-emerald-500/30";
  else if (isMed)
    colorClasses = "text-yellow-400 bg-yellow-500/10 border-yellow-500/30";

  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-medium border ${colorClasses}`}
    >
      <ShieldCheck className="w-3 h-3" />
      {pct}%
    </span>
  );
}

function DetectionCard({ detection, index }) {
  const [copied, setCopied] = useState(false);
  const { bbox, text, confidence } = detection;

  const handleCopy = async () => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.3, delay: index * 0.08 }}
      className="group glass rounded-xl p-4 hover:bg-slate-800/50 transition-colors duration-200"
    >
      {/* Header row */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
            <span className="text-xs font-bold text-emerald-400">
              #{index + 1}
            </span>
          </div>
          <ConfidenceBadge confidence={confidence} />
        </div>

        {text && (
          <button
            onClick={handleCopy}
            className="p-1.5 rounded-lg hover:bg-white/5 transition-colors"
            title="Copy plate text"
          >
            {copied ? (
              <Check className="w-4 h-4 text-emerald-400" />
            ) : (
              <Copy className="w-4 h-4 text-slate-500 group-hover:text-slate-300 transition-colors" />
            )}
          </button>
        )}
      </div>

      {/* Plate text */}
      <div className="mb-3">
        {text ? (
          <button
            onClick={handleCopy}
            className="font-mono-plate text-xl font-bold text-white tracking-wider hover:text-emerald-300 transition-colors cursor-pointer text-left"
          >
            {text}
          </button>
        ) : (
          <span className="text-sm text-slate-500 italic">
            No text detected
          </span>
        )}
      </div>

      {/* Bbox coordinates */}
      <div className="flex items-center gap-1.5 text-xs text-slate-500">
        <ScanLine className="w-3 h-3" />
        <span className="font-mono">
          [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]
        </span>
      </div>
    </motion.div>
  );
}

export default function ResultsPanel({ detections = [], filename = "" }) {
  if (detections.length === 0) return null;

  return (
    <motion.div
      initial={{ opacity: 0, x: 30 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full h-full flex flex-col"
    >
      {/* Panel header */}
      <div className="flex items-center justify-between px-1 mb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">Detections</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {detections.length} plate{detections.length !== 1 ? "s" : ""} found
            {filename ? ` in ${filename}` : ""}
          </p>
        </div>
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20">
          <div className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
          <span className="text-xs font-medium text-emerald-400">Live</span>
        </div>
      </div>

      {/* Cards list */}
      <div className="flex-1 overflow-y-auto space-y-3 pr-1 -mr-1">
        {detections.map((det, i) => (
          <DetectionCard key={i} detection={det} index={i} />
        ))}
      </div>

      {/* Summary footer */}
      <div className="mt-4 pt-4 border-t border-slate-800/60">
        <div className="grid grid-cols-2 gap-3">
          <div className="glass rounded-lg p-3 text-center">
            <p className="text-2xl font-bold gradient-text">
              {detections.length}
            </p>
            <p className="text-xs text-slate-500 mt-1">Plates Found</p>
          </div>
          <div className="glass rounded-lg p-3 text-center">
            <p className="text-2xl font-bold gradient-text">
              {detections.length > 0
                ? (
                    (detections.reduce((sum, d) => sum + d.confidence, 0) /
                      detections.length) *
                    100
                  ).toFixed(0)
                : 0}
              %
            </p>
            <p className="text-xs text-slate-500 mt-1">Avg Confidence</p>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
