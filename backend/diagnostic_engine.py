"""
diagnostic_engine.py
====================

Rule-based multimodal stress diagnostic tiering and breathing regulation
protocol mapping for StressSense AI.

Note: Maps uncalibrated experimental fusion scores in [0.0, 1.0] into
descriptive severity bands and paced-breathing exercises for research
demonstration. Not a clinical diagnostic or medical treatment tool.
"""

from typing import Any, Dict, List, Optional


class StressDiagnosticEngine:
    """Maps fusion, physiology, and video scores to diagnostic tiers and breathing protocols."""

    @staticmethod
    def evaluate(
        fusion_score: Optional[float],
        physio_prob: Optional[float] = None,
        video_prob: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate multimodal scores and return a structured diagnostic dictionary, or None if unavailable."""
        if fusion_score is None:
            return None

        score_norm = round(max(0.0, min(1.0, float(fusion_score))), 4)
        score_pct = round(score_norm * 100.0, 1)

        if score_pct < 25.0:
            tier_id = 1
            level = "Low / Autonomic Baseline"
            severity_code = "GREEN"
            hex_color = "#22C55E"
            summary = (
                "Experimental estimate aligns with a low-arousal resting baseline. "
                "No acute autonomic or facial strain signature is indicated."
            )
            breathing = {
                "name": "Coherent Resonance",
                "pattern": "5.5s Inhale - 5.5s Exhale",
                "inhale_sec": 5.5,
                "hold_in_sec": 0.0,
                "exhale_sec": 5.5,
                "hold_out_sec": 0.0,
                "cycles": 6,
                "duration_sec": 66,
                "mechanism": "Maximizes heart rate variability (HRV) and baroreflex sensitivity.",
            }
            secondary_actions = [
                "Maintain steady nasal breathing and neutral posture.",
                "Continue current cognitive activity without intervention.",
            ]
        elif score_pct < 50.0:
            tier_id = 2
            level = "Mild Cognitive Load"
            severity_code = "YELLOW"
            hex_color = "#EAB308"
            summary = (
                "Experimental estimate suggests mild task engagement or cognitive load "
                "within manageable limits."
            )
            breathing = {
                "name": "Box Breathing",
                "pattern": "4s Inhale - 4s Hold - 4s Exhale - 4s Hold",
                "inhale_sec": 4.0,
                "hold_in_sec": 4.0,
                "exhale_sec": 4.0,
                "hold_out_sec": 4.0,
                "cycles": 4,
                "duration_sec": 64,
                "mechanism": "Stabilizes CO2 tolerance, attentional focus, and autonomic pacing.",
            }
            secondary_actions = [
                "Relax shoulder and brow tension between task blocks.",
                "Take a brief 60-second visual break from the screen.",
            ]
        elif score_pct < 75.0:
            tier_id = 3
            level = "Moderate Sympathetic Arousal"
            severity_code = "ORANGE"
            hex_color = "#F97316"
            summary = (
                "Experimental estimate indicates elevated sympathetic arousal across "
                "monitored modalities. Paced down-regulation is recommended."
            )
            breathing = {
                "name": "4-7-8 Breathing",
                "pattern": "4s Inhale - 7s Hold - 8s Exhale",
                "inhale_sec": 4.0,
                "hold_in_sec": 7.0,
                "exhale_sec": 8.0,
                "hold_out_sec": 0.0,
                "cycles": 4,
                "duration_sec": 76,
                "mechanism": "Extended exhalation stimulates vagal tone to slow heart rate and EDA.",
            }
            secondary_actions = [
                "Perform 4 cycles of 4-7-8 paced breathing before the next task.",
                "Hydrate and drop jaw/brow muscular tension.",
            ]
        else:
            tier_id = 4
            level = "High Acute Distress"
            severity_code = "RED"
            hex_color = "#EF4444"
            summary = (
                "Experimental estimate indicates high autonomic and/or facial distress arousal. "
                "Immediate recovery pacing is recommended."
            )
            breathing = {
                "name": "Physiological Sigh",
                "pattern": "3.5s Double-Inhale - 7s Extended Exhale",
                "inhale_sec": 3.5,
                "hold_in_sec": 0.0,
                "exhale_sec": 7.0,
                "hold_out_sec": 0.0,
                "cycles": 5,
                "duration_sec": 52,
                "mechanism": "Re-expands alveoli for rapid CO2 offload and activates the vagal brake.",
            }
            secondary_actions = [
                "Pause demanding cognitive tasks and run 5 Physiological Sigh cycles.",
                "Re-evaluate a fresh window after 1-2 minutes of recovery.",
            ]

        indicators: List[str] = []
        if physio_prob is not None:
            indicators.append(f"Physiology branch score: {float(physio_prob) * 100.0:.1f}% (uncalibrated RF).")
        else:
            indicators.append("Physiology branch unavailable; diagnostic derived without autonomic input.")

        if video_prob is not None:
            indicators.append(f"Upper-face video branch score: {float(video_prob) * 100.0:.1f}% (uncalibrated RF).")
        else:
            indicators.append("Upper-face video branch unavailable; diagnostic derived without facial input.")

        if physio_prob is not None and video_prob is not None:
            diff = abs(float(physio_prob) - float(video_prob))
            if diff >= 0.45:
                indicators.append(
                    f"Cross-modal divergence detected ({diff * 100.0:.1f} percentage points between physiology and video)."
                )
            else:
                indicators.append("Physiology and upper-face video branches are broadly concordant.")

        return {
            "score_normalized": score_norm,
            "score_percent": score_pct,
            "tier_id": tier_id,
            "level": level,
            "severity_code": severity_code,
            "hex_color": hex_color,
            "summary": summary,
            "physiological_indicators": indicators,
            "recommended_breathing": breathing,
            "secondary_actions": secondary_actions,
        }
