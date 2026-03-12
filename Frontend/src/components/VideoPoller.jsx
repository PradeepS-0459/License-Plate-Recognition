"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Download, Play, CheckCircle2 } from "lucide-react";

const STAGE_MESSAGES = [
  { text: "Uploading video…", duration: 3000 },
  { text: "Initializing YOLOv8 Engine…", duration: 5000 },
  { text: "Extracting Frames & Running OCR…", duration: null }, // stays until done
];

export default function VideoPoller({ taskId, onComplete, onError }) {
  const [status, setStatus] = useState("Pending");
  const [progress, setProgress] = useState(0);
  const [stageIndex, setStageIndex] = useState(0);
  const [resultUrl, setResultUrl] = useState(null);
  const [completed, setCompleted] = useState(false);
  const intervalRef = useRef(null);

  // Stage text cycling
  useEffect(() => {
    const stage = STAGE_MESSAGES[stageIndex];
    if (stage?.duration && stageIndex < STAGE_MESSAGES.length - 1) {
      const timer = setTimeout(
        () => setStageIndex((i) => i + 1),
        stage.duration,
      );
      return () => clearTimeout(timer);
    }
  }, [stageIndex]);

  // Polling
  const poll = useCallback(async () => {
    try {
      const res = await fetch(`/api/task-status/${taskId}`);
      if (!res.ok) throw new Error("Failed to fetch task status");

      const data = await res.json();
      setStatus(data.status);
      setProgress(data.progress || 0);

      if (data.status === "Completed") {
        clearInterval(intervalRef.current);
        setResultUrl(data.result_url);
        setCompleted(true);
        onComplete?.(data);
      } else if (data.status === "Failed") {
        clearInterval(intervalRef.current);
        onError?.(data.error || "Video processing failed");
      }
    } catch (err) {
      // Don't stop polling on network blips
      console.error("Poll error:", err);
    }
  }, [taskId, onComplete, onError]);

  useEffect(() => {
    if (!taskId) return;

    // Initial poll
    poll();

    // Poll every 2.5s
    intervalRef.current = setInterval(poll, 2500);

    return () => clearInterval(intervalRef.current);
  }, [taskId, poll]);

  if (completed && resultUrl) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, ease: "easeOut" }}
        className="w-full space-y-4"
      >
        {/* Success badge */}
        <div className="flex items-center gap-2 text-emerald-400">
          <CheckCircle2 className="w-5 h-5" />
          <span className="text-sm font-medium">Processing complete</span>
        </div>

        {/* Video player */}
        <div className="rounded-xl overflow-hidden glass">
          <video
            src={resultUrl}
            controls
            autoPlay
            muted
            className="w-full h-auto"
            style={{ maxHeight: "70vh" }}
          >
            Your browser does not support the video tag.
          </video>
        </div>

        {/* Download button */}
        <a
          href={resultUrl}
          download
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 text-sm font-medium hover:bg-emerald-500/25 transition-all duration-200"
        >
          <Download className="w-4 h-4" />
          Download Processed Video
        </a>
      </motion.div>
    );
  }

  // Loading state
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="w-full flex flex-col items-center justify-center py-20 px-8"
    >
      {/* Animated ring */}
      <div className="relative w-32 h-32 mb-8">
        {/* Outer glow ring */}
        <svg className="w-full h-full animate-spin-slow" viewBox="0 0 128 128">
          <defs>
            <linearGradient
              id="ring-gradient"
              x1="0%"
              y1="0%"
              x2="100%"
              y2="100%"
            >
              <stop offset="0%" stopColor="#10b981" />
              <stop offset="50%" stopColor="#06b6d4" />
              <stop offset="100%" stopColor="#6366f1" />
            </linearGradient>
          </defs>
          <circle
            cx="64"
            cy="64"
            r="56"
            fill="none"
            stroke="rgba(148, 163, 184, 0.08)"
            strokeWidth="4"
          />
          <circle
            cx="64"
            cy="64"
            r="56"
            fill="none"
            stroke="url(#ring-gradient)"
            strokeWidth="4"
            strokeLinecap="round"
            strokeDasharray={`${progress * 3.52} 352`}
            transform="rotate(-90 64 64)"
            style={{
              filter: "drop-shadow(0 0 8px rgba(16, 185, 129, 0.4))",
              transition: "stroke-dasharray 0.5s ease",
            }}
          />
        </svg>

        {/* Center icon */}
        <div className="absolute inset-0 flex items-center justify-center">
          <motion.div
            animate={{ scale: [1, 1.1, 1] }}
            transition={{ duration: 2, repeat: Infinity, ease: "easeInOut" }}
          >
            <Play className="w-8 h-8 text-emerald-400/80" />
          </motion.div>
        </div>

        {/* Progress text */}
        {progress > 0 && (
          <div className="absolute -bottom-1 left-1/2 -translate-x-1/2 text-xs font-mono text-emerald-400">
            {progress}%
          </div>
        )}
      </div>

      {/* Stage text with animation */}
      <AnimatePresence mode="wait">
        <motion.p
          key={stageIndex}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.3 }}
          className="text-lg font-medium text-slate-300 mb-2"
        >
          {STAGE_MESSAGES[stageIndex].text}
        </motion.p>
      </AnimatePresence>

      <p className="text-sm text-slate-500">
        Status: <span className="text-slate-400">{status}</span>
      </p>

      {/* Subtle pulsing dots */}
      <div className="flex gap-1.5 mt-6">
        {[0, 1, 2].map((i) => (
          <motion.div
            key={i}
            animate={{ opacity: [0.3, 1, 0.3] }}
            transition={{
              duration: 1.5,
              repeat: Infinity,
              delay: i * 0.3,
              ease: "easeInOut",
            }}
            className="w-1.5 h-1.5 rounded-full bg-emerald-400"
          />
        ))}
      </div>
    </motion.div>
  );
}
