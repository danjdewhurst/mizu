# Mizu

[Open the pond](https://mizu.ddewhurst.com) and tilt your phone to guide five koi. Tap the water to feed them, drag a finger across the surface to make waves, or hold still on the water to bring in rain.

[![Five koi swim over a stone pond bed between flowering water lilies](docs/pond.jpg)](https://mizu.ddewhurst.com)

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

The pond runs in a browser with WebGL 2. The app processes sensor data on the device and synthesizes sound with Web Audio. All artwork and fonts ship with the app. Blender builds every fish, stone, leaf and flower from the scripts in [`blender/`](blender).

- [Motion](public/motion.js) reads acceleration with gravity, accounts for screen rotation and calibrates the neutral angle.
- [Simulation](public/pond.js) steers the fish, animates their spines and solves the wave equation on a grid.
- [Renderer](public/render.js) bends the koi meshes along their spines and lights them under water. It then refracts the scene, reflects the sky and draws the lilies on top.
- [Shaders](public/shaders.js) trace sunbeams through the waves, so ripples focus light on the pond bed and on the fish.
- [Quality](public/quality.js) lowers the detail when a device cannot keep up.
- [Audio](public/audio.js) mixes filtered noise with notes from two pentatonic scales.

## Development

Use Node.js 24 or newer. The app has no build step or runtime package dependencies.

```sh
npm test
npm run measure
npm run dev
```

The development command downloads Wrangler on first use. Any static web server can also serve `public/`. Use HTTPS to test motion on a phone. The benchmark uses seeded simulation inputs and excludes browser graphics work.

## Artwork

Blender 5.2 builds the artwork without a graphics card or downloaded models. Each script writes to `public/art/`. The system `python3` needs Pillow and NumPy.

```sh
blender -b --factory-startup --python-exit-code 1 -P blender/bed.py
blender -b --factory-startup --python-exit-code 1 -P blender/sky.py
blender -b --factory-startup --python-exit-code 1 -P blender/koi.py
blender -b --factory-startup --python-exit-code 1 -P blender/lilies.py
```

| Script | Result |
| --- | --- |
| [bed.py](blender/bed.py) | Drops about 3,000 stones with rigid body physics, then renders their colour, sunlight and depth |
| [sky.py](blender/sky.py) | Renders the clouds and the maple canopy that the water reflects |
| [koi.py](blender/koi.py) | Models a koi, paints four varieties and exports the mesh |
| [lilies.py](blender/lilies.py) | Renders water lilies by day and by moonlight, petals, leaves and food |

## Cloudflare

[Wrangler](wrangler.jsonc) publishes the contents of `public/` as Cloudflare Workers Static Assets. To deploy a fork, change the Worker name and custom domain to your own. Sign in to Cloudflare and run `npm run deploy`. The command runs the tests before deployment.

## License

Mizu uses the [MIT License](LICENSE). The bundled fonts retain their SIL Open Font Licenses for [DM Sans](public/art/sans-LICENSE) and [Cormorant Garamond](public/art/serif-LICENSE).
