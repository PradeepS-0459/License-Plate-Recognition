"use client";

import { useState, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ScanLine, RotateCcw, Zap } from "lucide-react";
import axios from "axios";

import Dropzone from "@/components/Dropzone";
import ImageCanvas from "@/components/ImageCanvas";
import VideoPoller from "@/components/VideoPoller";
import ResultsPanel from "@/components/ResultsPanel";
import Toast from "@/components/Toast";

const IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp"];

// Direct backend URL — video uploads bypass the Next.js proxy
// (proxy has a body size limit that rejects large files)
const BACKEND_URL = "http://localhost:8000";

export default function HomePage() {
  // App state machine: idle | uploading | processing | results | video-polling
  const [appState, setAppState] = useState("idle");
  const [toasts, setToasts] = useState([]);

  // Image state
  const [imageSrc, setImageSrc] = useState(null);
  const [detections, setDetections] = useState([]);
  const [filename, setFilename] = useState("");

  // Video state
  const [taskId, setTaskId] = useState(null);

  const addToast = useCallback((message, type = "info") => {
    const id = Date.now();
    setToasts((prev) => [...prev, { id, message, type }]);
  }, []);

  const removeToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const resetAll = useCallback(() => {
    setAppState("idle");
    setImageSrc(null);
    setDetections([]);
    setFilename("");
    setTaskId(null);
  }, []);

  const handleFileSelected = useCallback(
    async (file) => {
      const ext = file.name.split(".").pop()?.toLowerCase();
      const isImage = IMAGE_EXTENSIONS.includes(ext);

      setFilename(file.name);

      if (isImage) {
        // ── Image: Synchronous processing ────────────────────────────────
        setAppState("uploading");

        // Show preview immediately
        const reader = new FileReader();
        reader.onload = (e) => setImageSrc(e.target.result);
        reader.readAsDataURL(file);

        try {
          setAppState("processing");

          const formData = new FormData();
          formData.append("file", file);

          const res = await axios.post("/api/process-image/", formData, {
            headers: { "Content-Type": "multipart/form-data" },
            timeout: 60000, // 60s for image processing
          });

          setDetections(res.data.detections || []);
          setAppState("results");

          if (res.data.detections?.length > 0) {
            addToast(
              `Found ${res.data.detections.length} plate${res.data.detections.length > 1 ? "s" : ""}!`,
              "success",
            );
          } else {
            addToast("No license plates detected in this image.", "info");
          }
        } catch (err) {
          console.error("Image processing error:", err);
          addToast(
            err.response?.data?.detail ||
              "Failed to process image. Please try again.",
            "error",
          );
          resetAll();
        }
      } else {
        // ── Video: Async Celery processing ───────────────────────────────
        setAppState("uploading");

        try {
          const formData = new FormData();
          formData.append("file", file);

          const res = await axios.post(
            `${BACKEND_URL}/api/process-video/`,
            formData,
            {
              headers: { "Content-Type": "multipart/form-data" },
              timeout: 300000, // 5 minutes for large video uploads
            },
          );

          setTaskId(res.data.task_id);
          setAppState("video-polling");
          addToast("Video uploaded! Processing has started.", "success");
        } catch (err) {
          console.error("Video upload error:", err);
          addToast(
            err.response?.data?.detail ||
              "Failed to upload video. Please try again.",
            "error",
          );
          resetAll();
        }
      }
    },
    [addToast, resetAll],
  );

  const handleVideoComplete = useCallback(
    (data) => {
      addToast("Video processing complete!", "success");
    },
    [addToast],
  );

  const handleVideoError = useCallback(
    (error) => {
      addToast(error || "Video processing failed.", "error");
    },
    [addToast],
  );

  const showResults = appState === "results" && detections.length > 0;

  return (
    <div className="min-h-screen flex flex-col">
      {/* ── Toast Layer ──────────────────────────────────────────── */}
      <AnimatePresence>
        {toasts.map((t) => (
          <Toast
            key={t.id}
            message={t.message}
            type={t.type}
            onClose={() => removeToast(t.id)}
          />
        ))}
      </AnimatePresence>

      {/* ── Header ───────────────────────────────────────────────── */}
      <header className="relative z-10 border-b border-slate-800/60">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 flex items-center justify-center shadow-lg shadow-emerald-500/20">
              <ScanLine className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-white tracking-tight">
                Plate<span className="gradient-text">Vision</span>{" "}
                <span className="text-slate-500 font-normal text-sm">AI</span>
              </h1>
            </div>
          </div>

          {appState !== "idle" && (
            <motion.button
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              onClick={resetAll}
              className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800/60 border border-slate-700/50 text-sm text-slate-300 hover:bg-slate-700/60 hover:text-white transition-all duration-200"
            >
              <RotateCcw className="w-4 h-4" />
              New Scan
            </motion.button>
          )}
        </div>

        {/* Animated gradient line */}
        <div className="absolute bottom-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-emerald-500/40 to-transparent" />
      </header>

      {/* ── Main Content ─────────────────────────────────────────── */}
      <main className="flex-1 max-w-7xl mx-auto w-full px-6 py-8">
        <AnimatePresence mode="wait">
          {/* ── Idle: Show dropzone ─────────────────────── */}
          {appState === "idle" && (
            <motion.div
              key="idle"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0, y: -20 }}
              className="flex flex-col items-center"
            >
              {/* Hero text */}
              <div className="text-center mb-10 max-w-2xl">
                <motion.div
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.1 }}
                  className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-medium mb-6"
                >
                  <Zap className="w-3.5 h-3.5" />
                  Powered by YOLOv8 + EasyOCR
                </motion.div>

                <motion.h2
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.2 }}
                  className="text-4xl md:text-5xl font-bold text-white mb-4 tracking-tight"
                >
                  Detect & Read{" "}
                  <span className="gradient-text">License Plates</span>
                </motion.h2>

                <motion.p
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.3 }}
                  className="text-slate-400 text-lg"
                >
                  Upload an image for instant detection or a video for
                  AI-powered batch processing
                </motion.p>
              </div>

              <div className="w-full max-w-2xl">
                <Dropzone
                  onFileSelected={handleFileSelected}
                  onError={(msg) => addToast(msg, "error")}
                />
              </div>
            </motion.div>
          )}

          {/* ── Uploading state ─────────────────────────── */}
          {appState === "uploading" && (
            <motion.div
              key="uploading"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex flex-col items-center justify-center py-20"
            >
              <div className="w-12 h-12 rounded-full border-2 border-slate-700 border-t-emerald-400 animate-spin mb-4" />
              <p className="text-slate-300 font-medium">Uploading…</p>
            </motion.div>
          )}

          {/* ── Processing image (scanning) ────────────── */}
          {appState === "processing" && (
            <motion.div
              key="processing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex flex-col items-center"
            >
              {imageSrc && (
                <div className="w-full max-w-3xl">
                  <ImageCanvas imageSrc={imageSrc} detections={[]} />
                  <p className="text-center text-sm text-slate-400 mt-4 animate-pulse">
                    Scanning for license plates…
                  </p>
                </div>
              )}
            </motion.div>
          )}

          {/* ── Image results ──────────────────────────── */}
          {appState === "results" && (
            <motion.div
              key="results"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className={`flex flex-col ${showResults ? "lg:flex-row" : ""} gap-6`}
            >
              {/* Media panel */}
              <div
                className={`${showResults ? "lg:flex-1 lg:min-w-0" : "w-full max-w-3xl mx-auto"}`}
              >
                {imageSrc && (
                  <ImageCanvas imageSrc={imageSrc} detections={detections} />
                )}
              </div>

              {/* Results sidebar */}
              {showResults && (
                <div className="lg:w-80 xl:w-96 lg:shrink-0">
                  <div className="lg:sticky lg:top-6">
                    <ResultsPanel detections={detections} filename={filename} />
                  </div>
                </div>
              )}
            </motion.div>
          )}

          {/* ── Video polling ──────────────────────────── */}
          {appState === "video-polling" && (
            <motion.div
              key="video"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="w-full max-w-3xl mx-auto"
            >
              <VideoPoller
                taskId={taskId}
                onComplete={handleVideoComplete}
                onError={handleVideoError}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* ── Footer ───────────────────────────────────────────────── */}
      <footer className="border-t border-slate-800/40 py-4">
        <div className="max-w-7xl mx-auto px-6 flex items-center justify-between text-xs text-slate-600">
          <span>PlateVision AI &copy; {new Date().getFullYear()}</span>
          <span className="flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            System Online
          </span>
        </div>
      </footer>
    </div>
  );
}
