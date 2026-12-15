# Flicker / Static-Glare Suppression

## Why it exists

Fire detection on CCTV false-fires on things that look like flame but never move: lamp
glow, LED status lights, headlight bloom, sun reflections off glass, and bright signage.
A real flame flickers — its confidence, centre and area change every frame. A lamp does
not.

The filter tracks each fire detection over time and, if it is statistically frozen,
drops the box (or marks it static) so the alert path sees "no fire" instead of a
permanent false alarm.

## Where the code lives

| Path | Role |
|---|---|
| `scripts/flicker_filter.py (extracted module)` | current v2 implementation (`FlickerFilter`, IoU-tracked, per-box) |
| `offline harness v1 (superseded)` | older v1 implementation (single global latch) — kept as reference |

CLI (`test_new_models.py`):

```text
--flicker N        window length in frames (default 10, 0 disables)
--fire-conf F      fire threshold (default 0.45)
--smoke-conf F     smoke threshold (default 0.45)
```

## v1 (old) — one global latch

A single set of buffers held the last `N` fire detections for the *whole frame*:

| Constant | Value |
|---|---|
| `FLICKER_N_FRAMES` | 10 |
| `FLICKER_CONF_STD` | 0.05 |
| `FLICKER_CENTER_DRIFT` | 0.01 |
| unlatch: conf std | >= 0.08 |
| unlatch: centre drift | >= 0.02 |

Problem: with two fires in frame (one real, one a lamp) the buffers interleave into one
"track", so the statistics describe neither object. Either the real fire gets latched
(missed alarm) or the lamp never latches (permanent false alarm). A single latch also
cannot represent "one box is static, the other is moving".

## v2 (current) — per-box IoU tracker

Implemented in `FlickerFilter`. Every fire detection is matched frame-over-frame to an
existing track by IoU; each track keeps its own history.

| Parameter | Default | Meaning |
|---|---|---|
| `FLICKER_MATCH_IOU` | 0.30 | minimum IoU to consider a detection the same object |
| `window` | 10 | frames of history per track (`--flicker`) |
| `conf_std` | 0.05 | confidence std below which a track may latch |
| `drift` | 0.01 | normalised centre drift below which a track may latch |
| `area_change` | 0.15 | relative area change below which a track may latch |
| `max_miss` | 5 | consecutive unmatched frames before a track is deleted |

Per-track history stores `(cx, cy, area, confidence)` for the last `window` frames.

State machine, evaluated once a track has a full window:

```text
LATCH   (static -> suppressed) when ALL of:
            conf std      < 0.05
            centre drift  < 0.01
            area change   < 0.15

UNLATCH (fire again, immediate) when ANY of:
            conf std      > 2 x 0.05   (0.10)
            centre drift  > 2 x 0.01   (0.02)
            area change   > 2 x 0.15   (0.30)
```

Asymmetry is deliberate: latching is conservative (needs all three metrics quiet) while
unlatching is aggressive (any one metric moving is enough), so a real flame that starts
dancing is back to "fire" on the very next frame instead of after a cooldown. Tracks
expire after 5 missed frames, so IDs recycle and a new object does not inherit an old
latch.

Only **fire** detections go through the filter (`fire_ids`); smoke is left alone, because
smoke plumes are legitimately static for long periods.

## Observed results

* Lamp / bulb / glare style boxes: latch within ~10 frames and stay suppressed.
* Real flames in `hs_fire_50_80.mp4`: confidence std is well above 0.05, never latches.
* Composite / composited effect clips (`chair_on_fire_effect.mp4`): the flames are baked
  into the video, so frame-to-frame variation is near zero and they **do** latch. This
  is the filter working as designed on synthetic content, but it means a real fire seen
  through a heavily compressed stream or a still frame could also latch. Not calibrated
  against real fire footage yet.

## Known limitations / next steps

1. Thresholds are inherited from the earlier test harness, not calibrated against a
   labelled set of night-time lamps and real fire. A short sweep on real footage would
   give the right `conf_std` / `drift` / `area_change`.
2. The filter is temporal only — a single-frame lamp still fires (needs the 10-frame
   warm-up). A cheap brightness/saturation gate (lamp glow is near-white and clipped)
   would suppress frame 1.
3. Not yet ported into the edgebox pipeline (`~/edgebox/src/inference_server.py`); it
   currently exists only in the offline test harness.
4. `max_miss=5` at 10 fps means a lamp that flickers off for 0.6 s restarts its window.
