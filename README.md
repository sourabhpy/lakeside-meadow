# Lakeside Meadow

An interactive, full-screen **WebGL2 + Canvas 2D** 3D lakeside meadow world built with Next.js, featuring procedural terrain, instanced grass and wildflowers, dynamic sky and celestial cycles, weather physics, and layered ambient & procedural audio.

**Try Now:** [https://lakeside-meadow.vercel.app/](https://lakeside-meadow.vercel.app/)

## The Scene

- **3D Terrain & Lake:** Procedural rolling hillside meadow overlooking a reflective lake with animated water ripples, shoreline highlights, distant mountains, and a subtle bloom/composite post-processing pass.
- **Instanced Grass & Wildflowers:** Thousands of wind-reactive grass blades and meadow wildflowers rendered with custom WebGL2 shaders, responding dynamically to wind speed, wind direction, and pointer physics.
- **Dynamic Sky & Celestial Cycle:** Continuous 24-hour sun and moon arc (`6:15 AM` sunrise to `5:45 PM` sunset; `6:15 PM` moonrise to `5:45 AM` moonset), twilight transitions, drifting volumetric-style clouds, twinkling night stars, and fireflies at dusk/night.
- **Atmospheric Weather:** Clear day/night, breezy wind gusts, and rainstorms complete with falling rain streaks, darkened storm clouds, occasional lightning bolts, and delayed thunderclaps.
- **Props & Wildlife:** Distant lakeside silhouette details, an interactive 3D oak tree on the lakeside ridge (with multi-level branching, bark-to-green tapered twigs, and time-of-day foliage), animated butterflies in flight and rest, and fireflies that glow during nighttime hours.

## Interactions & Controls

### Direct World Interactions (Mouse & Touch)
- **Pull & Shake the Tree:** Click/press and drag anywhere on the lakeside tree's trunk or canopy to bend it in 3D from any side with continuous rope-stretch audio. Release to let elastic spring physics snap it back, shedding fluttering leaves on violent shakes and during breezy weather.
- **Brush & Ripple the Grass:** Move your cursor or drag your finger across the meadow to part and ripple grass blades along a 16-point directional trail, triggering procedural grass rustle audio.
- **Pluck & Fling Grass Tufts:** Click/press and hold on the meadow grass, then drag to pluck a tuft of grass blades; release to send individual strands flying and snapping back into the breeze with a procedural pluck sound.
- **Rotate Camera View:** Click/touch in the sky above the meadow and drag horizontally to pan the camera yaw (`360°`) around the lakeside horizon. Gentle auto-rotation runs when idle.

### Floating Control Bar (Bottom-Right)
- **Randomize (`Dice` icon):** Randomizes weather mode (`Clear`, `Breeze`, `Rain`), time of day, and camera viewing angle in one click.
- **Weather Mode (`Clear` / `Breeze` / `Rain`):**
  - **Clear:** Calm breeze, birdsong during daytime, crickets at night.
  - **Breeze:** Stronger directional wind waves across grass, flowers, and clouds with wind ambience.
  - **Rain:** Rain streaks, storm clouds, occasional lightning flashes with delayed thunderclaps, and rain/thunderstorm audio.
- **Time of Day (`Clock` icon):** Opens a 24-hour time slider (`12:00 AM` – `11:45 PM`, 15-minute steps) that smoothly animates the sun/moon and transitions day/night lighting. Click **Auto** to return to the continuous real-time/simulation cycle.
- **Ambient Sound (`Volume` icon):** Mutes or unmutes all ambient audio tracks and procedural sound effects. *(Audio unlocks automatically on your first click, tap, or keypress.)*

## Audio Engine (`lib/ambientAudio.ts` + `public/audio/`)

- **5 Looping Ambient Tracks:**
  - `birds-singing.wav` (Clear Day)
  - `night-crickets.wav` (Clear Night)
  - `wind-ambience.wav` (Breeze)
  - `rain-thunderstorm.wav` (Rain Day)
  - `calm-thunderstorm.wav` (Rain Night)
- **Procedural & Interactive Web Audio Effects:** Real-time synthesized grass snap/pluck sound when pulling tufts, continuous rope-stretch audio (`rope-stretch.mp3`) while pulling the tree, and filtered pink-noise thunderclaps synchronized with lightning flashes.

## Getting Started

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

### Production Build

```bash
npx tsc --noEmit
npx next build --webpack
npm run start
```
