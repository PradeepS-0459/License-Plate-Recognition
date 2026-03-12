"use client";

import { useState, useRef, useCallback } from "react";
import { motion } from "framer-motion";
import { Upload, ImageIcon, Film, Sparkles } from "lucide-react";

const ACCEPTED_IMAGE_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/bmp",
];
const ACCEPTED_VIDEO_TYPES = [
  "video/mp4",
  "video/avi",
  "video/quicktime",
  "video/x-matroska",
];
const ALL_ACCEPTED = [...ACCEPTED_IMAGE_TYPES, ...ACCEPTED_VIDEO_TYPES];

export default function Dropzone({
  onFileSelected,
  onError,
  disabled = false,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef(null);

  const validateFile = useCallback(
    (file) => {
      if (!file) return false;

      // Check by MIME type first, then extension fallback
      const ext = file.name.split(".").pop()?.toLowerCase();
      const validExts = [
        "jpg",
        "jpeg",
        "png",
        "webp",
        "bmp",
        "mp4",
        "avi",
        "mov",
        "mkv",
      ];

      if (!ALL_ACCEPTED.includes(file.type) && !validExts.includes(ext)) {
        onError?.(
          `"${file.name}" is not a supported file type. Please upload an image or video.`,
        );
        return false;
      }

      // 500MB max
      if (file.size > 500 * 1024 * 1024) {
        onError?.("File size exceeds 500MB limit.");
        return false;
      }

      return true;
    },
    [onError],
  );

  const handleFile = useCallback(
    (file) => {
      if (validateFile(file)) {
        onFileSelected?.(file);
      }
    },
    [validateFile, onFileSelected],
  );

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragging(false);
      if (disabled) return;

      const file = e.dataTransfer?.files?.[0];
      if (file) handleFile(file);
    },
    [disabled, handleFile],
  );

  const handleDragOver = useCallback(
    (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!disabled) setIsDragging(true);
    },
    [disabled],
  );

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleInputChange = useCallback(
    (e) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
      e.target.value = "";
    },
    [handleFile],
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full"
    >
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => !disabled && inputRef.current?.click()}
        className={`
          relative group cursor-pointer rounded-2xl border-2 border-dashed
          transition-all duration-300 ease-out
          ${disabled ? "opacity-50 cursor-not-allowed" : ""}
          ${
            isDragging
              ? "border-emerald-400 bg-emerald-500/5 scale-[1.02] shadow-[0_0_40px_rgba(16,185,129,0.15)]"
              : "border-slate-700/60 hover:border-slate-500/60 hover:bg-slate-800/30"
          }
        `}
      >
        {/* Glow border effect on hover */}
        <div
          className={`
            absolute inset-0 rounded-2xl opacity-0 transition-opacity duration-300 pointer-events-none
            ${isDragging ? "opacity-100" : "group-hover:opacity-60"}
          `}
          style={{
            background:
              "linear-gradient(135deg, rgba(16,185,129,0.08) 0%, rgba(6,182,212,0.08) 50%, rgba(99,102,241,0.08) 100%)",
          }}
        />

        <div className="relative flex flex-col items-center justify-center py-16 px-8 md:py-20">
          {/* Animated icon */}
          <motion.div
            animate={isDragging ? { scale: 1.15, y: -5 } : { scale: 1, y: 0 }}
            transition={{ type: "spring", stiffness: 300, damping: 20 }}
            className="relative mb-6"
          >
            <div
              className={`
                w-20 h-20 rounded-2xl flex items-center justify-center
                transition-all duration-300
                ${
                  isDragging
                    ? "bg-emerald-500/15 shadow-[0_0_30px_rgba(16,185,129,0.2)]"
                    : "bg-slate-800/60 group-hover:bg-slate-700/60"
                }
              `}
            >
              <Upload
                className={`w-9 h-9 transition-colors duration-300 ${
                  isDragging
                    ? "text-emerald-400"
                    : "text-slate-400 group-hover:text-slate-300"
                }`}
              />
            </div>

            {/* Sparkle accent */}
            <motion.div
              animate={{ rotate: 360 }}
              transition={{ duration: 8, repeat: Infinity, ease: "linear" }}
              className="absolute -top-2 -right-2"
            >
              <Sparkles className="w-5 h-5 text-emerald-400/50" />
            </motion.div>
          </motion.div>

          {/* Text */}
          <h3
            className={`text-lg font-semibold mb-2 transition-colors duration-300 ${
              isDragging ? "text-emerald-300" : "text-slate-200"
            }`}
          >
            {isDragging ? "Drop to analyze" : "Drop an image or video here"}
          </h3>

          <p className="text-sm text-slate-400 mb-6 text-center max-w-sm">
            or click to browse — supports JPG, PNG, WebP, MP4, AVI, MOV
          </p>

          {/* Format badges */}
          <div className="flex flex-wrap items-center justify-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/50 text-xs text-slate-400">
              <ImageIcon className="w-3.5 h-3.5" />
              Images
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/50 text-xs text-slate-400">
              <Film className="w-3.5 h-3.5" />
              Videos
            </span>
            <span className="inline-flex items-center px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/50 text-xs text-slate-500">
              Max 500MB
            </span>
          </div>
        </div>

        {/* Hidden file input */}
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.webp,.bmp,.mp4,.avi,.mov,.mkv"
          onChange={handleInputChange}
          className="hidden"
        />
      </div>
    </motion.div>
  );
}
