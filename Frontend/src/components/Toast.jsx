"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, CheckCircle, AlertTriangle, Info } from "lucide-react";

const icons = {
  success: CheckCircle,
  error: AlertTriangle,
  info: Info,
};

const colors = {
  success: "text-emerald-400 border-emerald-500/30 bg-emerald-500/10",
  error: "text-red-400 border-red-500/30 bg-red-500/10",
  info: "text-cyan-400 border-cyan-500/30 bg-cyan-500/10",
};

export default function Toast({
  message,
  type = "info",
  onClose,
  duration = 4000,
}) {
  const [visible, setVisible] = useState(true);
  const Icon = icons[type] || icons.info;

  useEffect(() => {
    const timer = setTimeout(() => {
      setVisible(false);
      setTimeout(onClose, 300);
    }, duration);
    return () => clearTimeout(timer);
  }, [duration, onClose]);

  return (
    <AnimatePresence>
      {visible && (
        <motion.div
          initial={{ opacity: 0, y: -20, scale: 0.95 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -20, scale: 0.95 }}
          transition={{ duration: 0.3, ease: "easeOut" }}
          className={`fixed top-6 right-6 z-50 flex items-center gap-3 px-5 py-3.5 rounded-xl border glass-strong shadow-2xl max-w-md ${colors[type]}`}
        >
          <Icon className="w-5 h-5 shrink-0" />
          <span className="text-sm font-medium text-slate-200">{message}</span>
          <button
            onClick={() => {
              setVisible(false);
              setTimeout(onClose, 300);
            }}
            className="ml-2 p-1 rounded-lg hover:bg-white/10 transition-colors shrink-0"
          >
            <X className="w-4 h-4 text-slate-400" />
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
