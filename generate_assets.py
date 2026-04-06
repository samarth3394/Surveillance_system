#!/usr/bin/env python3
"""
generate_assets.py — run once to create static placeholder assets.
Not part of the main surveillance pipeline.
"""
import os

def make_no_signal_png(out_path="static/no_signal.png"):
    """Create a simple 'NO SIGNAL' placeholder PNG using only stdlib."""
    try:
        import cv2
        import numpy as np
        img = np.zeros((480, 640, 3), dtype="uint8")
        cv2.putText(img, "NO SIGNAL", (160, 250), cv2.FONT_HERSHEY_SIMPLEX,
                    2, (80, 80, 80), 3, cv2.LINE_AA)
        cv2.imwrite(out_path, img)
        print(f"Created: {out_path}")
    except Exception as e:
        print(f"Could not create placeholder: {e}")

if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    make_no_signal_png()
