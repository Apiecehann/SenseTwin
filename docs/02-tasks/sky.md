# 02 Tasks — the sky a scene stands in

## 11. The sky

`AppearanceCfg.sky` is a `SkyCfg | None`: the environment behind everything, or `None` for a scene with no background of
its own. It is stated here rather than as a scene field because it is what a *camera* draws — the ball is
`deps.newton_sky` and the reason a sky has to be a ball is `docs/04-hardware` §9 — and it is the one statement about a
run's look that is neither per episode nor per environment.

| field | what it is |
|---|---|
| `image` | a path to the **equirectangular** map the ball wears — its first row at the zenith, its left edge at `+x` — or `None` for a ball that wears none, which is a flat sky in the ball's own colour |
| `radius` | how far out the ball stands [m]. A sky box belongs at infinity, so this wants to be far past the scene; it is refused if it does not enclose the scene's own bodies, because a ray that leaves the ball is a miss and not a sky |
| `segments` | latitude bands from pole to pole [-]. The ball is `4 * segments ** 2` triangles and the longitudes are twice the latitudes, so an equirectangular map's texels stay close to square; below 4 the map reads as facets |

- **One ball, drawn by every environment.** The builder's world bookkeeping leaves a shape added in the `MODEL_INIT`
  window in the *global* world, where the renderer tests it for every environment's rays: one run has one sky and every
  environment stands in it. There is no `chance` and no `draw` field for that reason — there is nothing per episode
  about it to draw — and the map is per collection, like the rig, where the paint and the maps are per environment.
- **The ball's brightness is not a setting.** What a frame draws where the sky is, *is* the map: the level that cancels
  the tracer's shading of the ball is measured from the light the tracer holds, so the same map is the same background
  under the renderer's own light and under a stated rig (`docs/04-hardware` §9). A run that wants a dimmer sky states a
  dimmer map.
- **`image=None` is a background, not an absence.** A ball with no map is drawn in its own colour as a flat sky, which
  is what a scene wants when the point is that the void is gone.
- **A sky needs a camera view.** The ball is drawn by a camera's renderer and levelled from the light arrays that
  renderer holds, so a sky beside a sensor block whose `entries` hold no camera is refused while the config is built: it
  would be a ball no frame carries, with nothing to read its level from.
- The map is bound when the scene is built, so the renderer loads it **once** rather than once per episode, and the
  statement is in the manifest (`docs/02-tasks` §10.3): two collections that differ only in the environment their scene
  stands in are two datasets.
