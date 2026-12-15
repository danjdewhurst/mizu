# Mizu

[Open the pond](https://mizu.ddewhurst.com) and tilt your phone to guide five koi. Tap the water to feed them, drag a finger across the surface to make waves, or hold still on the water to bring in rain.

[![Five koi swim beneath ripples between flowering water lilies](docs/pond.jpg)](https://mizu.ddewhurst.com)

## Controls

On a phone, hold the device at a comfortable angle and tap **Enable motion**. Grant motion access if prompted. The crosshair sets a new neutral angle. Shake the phone for a shower of petals.

| Action | Phone | Desktop |
| --- | --- | --- |
| Guide the koi | Tilt | Arrow keys or enable motion and move the pointer |
| Feed the fish | Tap | Click or press F |
| Make ripples | Drag | Drag |
| Start rain | Press and hold | Hold the mouse button or R |
| Scatter petals | Shake | Space |

The three buttons at the top control sound, moonlight and immersive view. With sound on, tilt changes the notes and stereo position. In moonlight, the fish leave luminous trails.

Gesture tips fade after you interact with the pond. Enter and exit immersive view to see them again.

## How it works

The pond runs in a browser with WebGL 2. The app processes sensor data on the device and synthesizes sound with Web Audio. All artwork and fonts ship with the app.

- [Motion](public/motion.js) reads acceleration with gravity, accounts for screen rotation and calibrates the neutral angle.
- [Simulation](public/pond.js) steers the fish, animates their spines and solves the wave equation on a grid.
- [Renderer](public/render.js) refracts the underwater scene through the wave surface, then draws lily pads, petals and droplets.
- [Audio](public/audio.js) mixes filtered noise with notes from two pentatonic scales.

## Development

Use Node.js 24 or newer. The app has no build step or runtime package dependencies.

```sh
npm test
npm run measure
npm run dev
```

The development command downloads Wrangler on first use. Any static web server can also serve `public/`. Use HTTPS to test motion on a phone. The benchmark uses seeded simulation inputs and excludes browser graphics work.

## Cloudflare

[Wrangler](wrangler.jsonc) publishes the contents of `public/` as Cloudflare Workers Static Assets. To deploy a fork, change the Worker name and custom domain to your own. Sign in to Cloudflare and run `npm run deploy`. The command runs the tests before deployment.

## License

Mizu uses the [MIT License](LICENSE). The bundled fonts retain their SIL Open Font Licenses for [DM Sans](public/art/sans-LICENSE) and [Cormorant Garamond](public/art/serif-LICENSE).
