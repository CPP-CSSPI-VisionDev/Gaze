# Gaze

**Attention-gated gesture control for physical devices.**

Gaze lets you control things in a room with your body — no remote, no app, no wake
word. A camera watches the room, and the system only acts when you are actually
looking at it. Look at the camera, make a gesture, and a light switch flips.

Built by the Gaze team for the Cal Poly Pomona CS Society Projects Initiative
(CSSPI), Fall 2026.

---

## The idea

Most gesture systems have the same problem: they fire by accident. You stretch, you
wave at someone, you reach for a glass — and the lights go off.

Gaze solves this with **attention gating**. The system estimates your head pose and
only listens for gestures while you are facing the camera. Your attention is the
wake signal, the way "Hey Siri" is for a smart speaker — except you don't have to
say anything.

---

## How it works

```
   You                 Raspberry Pi 5              ESP32              Wall switch
    |                        |                       |                     |
    |-- look at camera ----->|                       |                     |
    |                   head pose:                   |                     |
    |                   attention ON                 |                     |
    |-- arm gesture -------->|                       |                     |
    |                   gesture detected             |                     |
    |                        |--- Wi-Fi command ---->|                     |
    |                        |   ("GazeNet")    servo turns --------------->|
    |                        |                       |              switch flips
```

1. A USB camera feeds video to a **Raspberry Pi 5**.
2. **MediaPipe** tracks the body and head in real time.
3. **Head-pose attention gating** decides whether the user is paying attention.
4. If attention is on, the gesture recognizer looks for a known arm gesture.
5. The Pi sends a command over Wi-Fi to an **ESP32**, which runs its own network
   (`GazeNet`) so the system needs no router.
6. The ESP32 drives a **servo** that physically flips a wall light switch.

Flipping the real switch (instead of using smart bulbs or mains wiring) means Gaze
works in any room, with no electrical work and no setup for the next person who
walks in.

---

## Current status

The MVP works end to end.

| Piece | Status |
|---|---|
| Hand / body tracking on Pi 5 | Working |
| Head-pose attention gating | Working |
| Two arm gestures → two switches | Working |
| Pi → ESP32 over `GazeNet` Wi-Fi | Working |
| Servo switch box (2 servos) | Working |
| Headless run on boot | Working |
| Range | Tested at ~20 ft, through a wall |

**Gestures**

| Gesture | Action |
|---|---|
| Right-arm swipe | Toggle switch 1 |
| Left-arm raise | Toggle switch 2 |

---

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 | Runs vision + gesture logic |
| Innomaker USB camera | Main sensor |
| ESP32 | Receives commands, drives servos |
| 2x servo | Physically flip the switches |
| Power bank | Powers the ESP32 |
| Separate supply | Powers the servos |
| 3D-printed switch box | Mounts over the existing wall switch |

The room we build for has no outlets near the switch, so everything runs on
battery. A charge lasts 3–5 hours, which is enough for a demo session.

---

## Repo layout

```
gaze/
├── vision/          # gesture recognition + head-pose attention gating (Pi 5)
├── firmware/        # ESP32 code: Wi-Fi, command handling, servo control
├── integration/     # glue that combines attention + gestures and sends commands
└── docs/            # notes, diagrams, meeting records
```

---

## Getting started

### On the Raspberry Pi 5

```bash
git clone https://github.com/CPP-CSSPI-VisionDev/gaze.git
cd gaze

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python integration/main.py
```

### On the ESP32

1. Open `firmware/` in the Arduino IDE (or PlatformIO).
2. Set your servo pins at the top of the sketch.
3. Flash the board.
4. On boot the ESP32 starts its own Wi-Fi network, `GazeNet`.
5. Point the Pi at that network — the Pi connects as a client.

---

## Roadmap

- [ ] True eye/gaze tracking instead of head pose (iris is too small at 3–5 m with
      the current camera)
- [ ] Infrared camera so the system works in a dark room
- [ ] More than one camera, so the same gesture controls different devices
      depending on where you are standing
- [ ] More device types — curtains, music, fans
- [ ] Cut the end-to-end loop under 200 ms consistently

---

## Team

Gaze is a CSSPI project at Cal Poly Pomona, Fall 2026.

| Name | Role |
|---|---|
| Tejas Jain | Lead |
| Havish Karthick | Assistant Lead — head-pose attention gating |
| Ryan Mora | Software — right-arm swipe gesture |
| Kevin Phon | Software — left-arm raise gesture |
| Lahari | Software — integration |
| Laura Castaneda | Electronics |
| Dean | Electronics |
| James Lents | Electronics |

Project Chair: Liam Buckman ([@lebuckman](https://github.com/lebuckman))

---
