# GAZE | Gesture Integration
**Developer:** Lahari Gudimella  
**Component:** Gesture Detection Integration  
**Branch:** `lahari/gesture-integration`

## Overview
This module integrates the gesture detection implementations developed by Ryan Mora and Kevin Phon into a single program.

The objective is to recognize gestures for two independent switches using one camera feed, while ensuring that gestures performed with one arm do not accidentally activate the other switch.

The integration uses MediaPipe Pose Landmarker to process body landmarks and passes the detected positions to both gesture detectors.

The original implementations have been preserved. Ryan's detection logic has been adapted into a reusable class for integration, while Kevin's existing detector is imported directly.

**Current status:** The integrated program runs successfully on Windows, and both switches have responded to their respective gestures during initial testing. 

Ryan - A sideways movement (Right Hand)
Kevin - An up-down movement (Left Hand)
