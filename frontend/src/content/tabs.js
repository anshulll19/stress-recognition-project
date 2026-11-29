import { Globe, HeartPulse, Video, Columns2, TrendingUp } from "lucide-react";

// One place to rename, reorder or add tabs.
export const TABS = [
  { to: "/", label: "Overview", icon: Globe, end: true },
  { to: "/physiological", label: "Physiological (Replay)", icon: HeartPulse },
  { to: "/video", label: "Video Analysis", icon: Video },
  { to: "/multimodal", label: "Multimodal (Replay)", icon: Columns2 },
  { to: "/trends", label: "Trends & Research", icon: TrendingUp },
];
