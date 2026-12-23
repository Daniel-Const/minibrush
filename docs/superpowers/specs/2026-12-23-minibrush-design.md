# minibrush: first version design

Status: draft, waiting for Daniel's approval.

Items marked **(call)** were decided by Claude, not by Daniel. Everything else was said or approved by Daniel, or was already in `notes/plan.md`.

## Why this exists

Texturing low poly pixel art is annoying today. Unwrapping is a struggle, and painting usually means making a texture in a separate app such as Photoshop or Paint, then shrinking it. It's messy. minibrush should do the whole job in one place, without fiddling.

Daniel models in Blender and uses the results in a game engine such as Godot.

The first model to paint is **Snelly the snail**, a low poly snail with a little jetpack and the official mascot. The painting order is flat base colours first, then shading, then details.

## Goals

1. Open a model and paint it without having to think about unwrapping.
2. Paint real, crisp texture pixels directly on the model. No downscaling step.
3. Make bad unwraps easy to fix by hand.
4. Go from Blender to minibrush to Godot without losing anything in the file.
5. Be properly usable for 3D game development: changing a model later is easy and never loses progress.
6. Stay small, and run smoothly on weak computers.
7. Be cute, fun, friendly and obvious. Every tool is on screen, not buried in a menu.

## Non-goals for this version

Modelling, realistic (PBR) materials, layers, soft transparency, FBX, playing animations, more than one texture per file, pen pressure, a web version.

## Anti-goals

It has failed, even if it technically works, if:

- the user has to understand UV maps before they can paint
- fixing a seam or changing pixel size destroys painting
- changing the model in Blender means painting it again
- saving loses a rig, an animation or a name that was in the file
- a tool can only be found through a menu or a shortcut
- it only feels smooth on a powerful computer

## Approaches considered

| Approach | Trade-off |
|---|---|
| **1. Our own small UI, drawn with wgpu (picked)** | Matches the mockup exactly and has the fewest dependencies. We have to build dragging, resizing, scaling and keyboard focus. |
| 2. egui, restyled | Ready-made, but the retro look needs mostly custom drawing anyway, and it lags behind wgpu releases. |
| 3. egui first, own UI later | Painting works sooner, but the UI is built twice. |

Daniel picked 1. The design needs only a few kinds of widget, and none of them involve typing. Bevy was ruled out for size.

## The main flow

```
open model -> set how chunky the pixels are -> paint -> save
```

There are no wizards or dialogs in this path.

- **(call)** On launch, Snelly is loaded and ready to paint, so there is something to play with straight away.
- **Open** uses the system file window. **(call)** Dropping a file on the window also works where the system supports it.
- The model is unwrapped automatically on open. The model and its map appear together.
- **(call)** The starting pixel size is the one that gives a 64 x 64 texture, or the closest that fits.

**What happens to UVs and textures already in the file (call)**

| File has | minibrush does |
|---|---|
| UVs and a texture, and every face has its own pixels | Keeps both, so earlier painting reopens as it was |
| UVs and a texture, but faces share pixels or the UVs leave the texture | Unwraps again and carries the colours over, with a message. Undo brings back the originals |
| Several textures, or only some parts textured | Merges everything into one texture, carrying the colours over |
| UVs, no texture | Unwraps again, because Blender adds default UVs that are rarely useful. Undo brings back the originals |
| No UVs | Unwraps |

If the file has plain coloured materials or vertex colours, those become the starting base colours **(call)**. The material colour is then set to white and the vertex colours are removed, because the engine would otherwise tint the painting with them.

A texture with up to 254 colours and up to 256 x 256 opens exactly. Anything larger or with more colours is converted to fit, with a clear message. The original file is not touched **(call)**.

## Pixels and palette

- The user picks **pixel size**, not texture size. A slider runs from chunky to fine with a live preview on the model. minibrush picks the smallest square power-of-two texture that fits, from 16 to 256 **(call on range)**.
- Pixels are the same size across the whole model.
- Each texture pixel stores a **palette number**, not a colour. Changing a palette colour recolours everything painted with it.
- The palette is made of **ramps**: four shades of one colour, dark to light **(call on four)**. Ramps built from an imported texture may have one to four shades, so no filler colours are invented.
- **(call)** There are at most 256 entries. Two are reserved: "blank", a plain light grey, and "clear", for cut-out pixels.
- **(call)** Clicking the selected swatch again opens a colour picker inside the Colours window. Changing a ramp's main colour regenerates its other three shades, and each shade can then be adjusted alone. A `+` swatch adds a ramp. A ramp can be removed when nothing uses it.
- **(call)** New models without colours start blank.
- **(call)** Fully see-through pixels already in a file, such as cut-out leaves, are kept on open and save. There is no tool to make them in this version, and brushes leave them alone.

## Tools

| Group | Tool | Behaviour |
|---|---|---|
| Base | **Fill** | Fills a face, a connected part, a patch of the same colour, or everything |
| | **Pick** | Selects the colour under the cursor |
| Shading | **Auto** | Shades the whole model as a starting point (below) |
| | **Lighten / Darken** | Moves pixels one step along their own ramp. Each pixel moves at most one step per stroke **(call)** |
| | **Dither** | A switch, not a brush **(call)**. While on, brushes and Auto affect a checkerboard of pixels, giving the pixel art blend |
| Details | **Pencil** | Paints the selected colour, one pixel by default |
| | **Line** | Drags a straight line, as seen on screen |
| | **Eraser** | Returns pixels to blank |
| Helper | **Mirror** | A switch. Paints the matching spot on the other side too |
| Always | **Undo / Redo** | Covers painting, palette changes, unwrap edits and pixel size |

**(call)** The selected tool's options appear as buttons in the Tools window: the fill mode for Fill, and a size from 1 to 4 pixels for brushes.

Behaviour that matters:

- One click with a one-pixel pencil changes exactly one texture pixel (two with Mirror on).
- Strokes cross seams with no gaps, and fast strokes leave no gaps. Brushes choose pixels by distance on the surface of the model, not on the map. They do not paint through to the far side.
- The user can paint on the model or on the map. Both show the change immediately.
- **(call)** Mirror works across the model's left/right plane (X = 0 in Blender and glTF). Each side has its own pixels, so sides can still differ. Where there is no matching spot, only the side under the cursor is painted.

**Auto shade.** It darkens undersides and creases and lightens tops, using only the shades in each pixel's own ramp. **(call)** It works from direction (facing up or down) plus how enclosed a spot is. It replaces the shade of every pixel but keeps its ramp, so pressing it twice gives the same result. It is one undo step.

## Unwrapping

**Results the automatic unwrapper must give**

- No two faces overlap, and every face gets at least one pixel.
- Pieces line up with the pixel grid. Edges of roughly rectangular faces run along pixel rows and columns.
- Pixel size is even: any face's pixels are within 25% of the chosen size, except faces too small for that **(call)**.
- Few pieces. Seams prefer sharp edges and gaps between parts.
- There is at least one empty pixel between pieces.
- The same input always gives the same result.

**Suggested method (builder may change it):** rejoin triangle pairs into quads, group faces into pieces by growing across the flattest edges, unfold each piece, turn it to match the grid, snap rectangular edges to whole pixels, then pack at whole-pixel positions with 90 degree turns. Quads are rejoined because glTF stores only triangles.

**Fixing it by hand**, from the Unwrap map window:

- **Auto**: unwrap again from scratch.
- **Cut**: click an edge, on the model or the map, to add a seam.
- **Join**: click a seam to attach the two pieces there. If they can't lie flat without overlapping, say so and change nothing.
- **Move (call, not in the mockup)**: drag a piece by whole pixels, and turn it by 90 degrees.

After Cut or Join, other pieces stay where they are when there is room.

**Hand fixes survive too (call).** Changing pixel size keeps every seam and piece, and only rescales and repacks them. Moved pieces may shift if they no longer fit. Only the Auto button starts from scratch. Seams are therefore stored separately from the packed layout from the start.

**Painting survives.** After any unwrap or pixel size change, each new pixel takes its colour from the same spot on the same face in the old texture. **(call)** While the slider is being tried out, every position is computed from the painting as it was before the slider moved, so sliding away and back loses nothing.

## Updating a model after painting it

**Reload model** brings in a newer export of the same model and keeps the painting. Example: Snelly is painted, then the jetpack gets fins in Blender.

- The new file supplies everything except the painting: shape, rig, animations, names.
- Paint is carried over wherever the surface still matches. **(call)** Matching uses part names, position and facing direction. Heavily reshaped areas come across roughly, which Daniel has accepted.
- **(call)** Seams are kept where their edges still exist. New or changed parts are unwrapped automatically and start with their material colour, or blank.
- **(call)** New and changed areas are highlighted briefly, so it's clear what still needs painting.
- **(call)** It is one undo step, and nothing on disk changes until Save.
- **(call)** minibrush remembers which file the model came from, so Reload is normally one click. If that file changes while minibrush is open, it offers to reload. Only a relative path is stored in the saved model, so no personal folder names end up in a shipped game. If the file can't be found, Reload asks for it.

Carry-over is built in step 2 for unwrap changes. It should look colours up through a general "where was this spot before?" step, so that Reload can reuse it with a different mesh.

## The interface

The approved mockup is `docs/superpowers/specs/assets/minibrush-mockup.html`. Open it in a browser. It is the reference for look and layout, and its code is throwaway.

- Retro game style: dark purple, pixel frames, pixel icons, a readable mixed-case pixel font.
- The model fills the whole window, and tool windows sit on top.
- Bottom left: Colours above Tools. Bottom right: Unwrap map. Top left: name and Pixel size. Top right: Undo, Redo, Open, Save, Hide all. **(call)** Three controls are not in the mockup: Reload next to Open, the game lighting switch next to Save, and Move in the map window. They follow the same style.
- Windows stay docked in their corners. They can be resized and collapsed, but not dragged around.
- A collapsed window becomes a labelled tab that still shows the key information, such as the current tool or colour. `Tab` or Hide all collapses or restores everything.
- The model slides and scales into the space the windows leave.
- The map scales in steps that keep its pixels crisp.
- Tools are grouped in working order: Base, Shading, Details, Helper.
- **(call)** On windows smaller than 1366 pixels wide, the map starts collapsed.
- **(call)** The interface scales in whole steps (1x, 2x, 3x), chosen from the screen, with a visible control to change it.
- **(call)** Hovering over a tool shows its name, shortcut and one plain sentence.
- **(call)** Window sizes and collapsed states are remembered.

**Controls (call)**

| Input | Action |
|---|---|
| Left drag on the model | Use the tool |
| Left drag on empty space, or right drag anywhere | Spin |
| Middle drag, or Shift + right drag | Pan |
| Scroll | Zoom |
| `1` to `0` | Tools, in the mockup's order |
| `Ctrl+Z`, `Ctrl+Shift+Z`, `Ctrl+O`, `Ctrl+S` | Undo, redo, open, save |

Every shortcut also has a visible button or an on-screen way to do it.

The model is shown in its true texture colours, with no lighting added **(call)**.

## Files

**glTF (`.glb`, and `.gltf` for opening)** comes first. **OBJ** comes second.

- Saving to glTF changes only the UVs, the texture, and the material settings needed to show it. Rigs, animations, names, extra data and unknown extensions come out intact. The one exception is vertex colours, as described above. Splitting vertices at seams must carry every vertex attribute along, including joints, weights and morph targets.
- The texture is embedded, and its sampler is set to nearest so pixels stay crisp in the engine.
- **Game lighting switch.** By default the saved model reacts to the game's lights. A visible switch, "Exactly as painted", saves it unlit (`KHR_materials_unlit`) so its colours match minibrush. The choice is saved in the file and read back on open. OBJ can't store it.
- All meshes in a file share one texture.
- OBJ saves an `.obj`, `.mtl` and `.png` together. It keeps quads and object names.
- **(call)** There is no separate project file. The texture is an indexed PNG, which stores the palette and pixel numbers itself. The ramp layout goes in a text chunk inside that PNG. If another app strips it, ramps are rebuilt from the colours.
- **(call)** The first save of a file that minibrush didn't make asks where to put it and suggests a new name, such as `snelly-painted.glb`. After that, Save writes to that file. Writes go to a temporary file first, so a crash can't leave a half-written model.
- **(call)** Closing with unsaved work asks first. A recovery copy is kept while painting.
- Files it can't handle, such as Draco-compressed glTF, give a plain message saying what's wrong and what to try.

## Technical shape

Decided: Rust, wgpu, our own UI. The rest of this section is **(call)**.

- **Painting runs on the CPU** on the array of palette numbers. The graphics card gets only the changed area, and looks up colours in the shader.
- **Drawing happens only when something changes.** There are no constant idle animations.
- wgpu uses Vulkan, Metal or DX12, with OpenGL as a fallback. Features stay within OpenGL ES 3.0 level limits so old machines work.
- Current versions: wgpu 31, winit 0.30 (0.31 is still in beta), rfd for file windows.
- The code is a workspace, so everything except the app can be tested without a window:

| Crate | Job | Depends on |
|---|---|---|
| `minibrush-core` | Mesh, unwrapping, palette, painting, auto shade, undo | nothing graphical |
| `minibrush-io` | glTF, OBJ, PNG | core |
| `minibrush-ui` | Windows, buttons, slider, swatches, pixel text | nothing about models |
| `minibrush` | The app: input, camera, wgpu drawing | all of the above |
| `xtask` | Benchmarks and round-trip checks | core, io, app |

- Linux is the main platform. Windows is kept building. macOS is not promised in this version.

## Testing

- **Core:** each unwrapping result above is checked on a set of models: cube, cylinder, sphere-like, open mesh, messy mesh, and Snelly. Painting, mirror, undo and paint carry-over have their own tests.
- **Every format, in both directions**, as asked for in the plan. Tests run the real Blender and Godot in the background: export from Blender, open and save in minibrush, then check in both apps that shape, names, rig, animations, UVs, texture pixels and the lighting switch are right. If an app is missing, the test says it was skipped.
- **Reload:** Snelly is painted, changed in Blender (a part added, a part moved, a part reshaped), and reloaded. Unchanged surfaces must keep every pixel.
- **Interface:** drawn offscreen and compared with saved images, including at a small window size.
- **Snelly** is built in Blender with a simple rig and one animation, so it also proves those survive. It is the sample model, a test model and the benchmark model.

## Performance

Running the app normally has **no restrictions**. Limits apply only in a separate benchmark command, which uses the same build.

The benchmark replays a fixed session: open, unwrap, spin, paint long strokes, undo, save. The "potato" profile limits CPU time and memory with systemd, limits the number of cores, and draws with Mesa's software renderer. CPU and memory limits were tried on Daniel's machine and work without admin rights. The core limit and wgpu on the software renderer are not yet tested. The CPU limit must use a short period, or its pauses will distort frame times.

**(call)** The potato profile starts as two cores at half speed with a 512 MB memory cap. Step 1 checks that this works with the software renderer. Until Daniel confirms the targets after the first run, a miss is reported but doesn't block work. After that, a miss fails the benchmark.

Starting targets **(call)**. They are guesses until the first benchmark run, and changing them needs Daniel's agreement:

| | Potato profile | Normal |
|---|---|---|
| Launch to first picture | 2 s | 0.5 s |
| Open and unwrap Snelly | 1 s | 0.1 s |
| 95% of frames while painting or spinning, 1280 x 720 | under 33 ms | under 8 ms |
| Memory | under 200 MB | not limited |
| Program size | under 15 MB | same |
| CPU use when idle | about 0% | about 0% |

These numbers catch slowdowns. They don't predict the speed of any particular old laptop, so a run on a real one is still worth doing.

## Build order

Each step ends with something that runs.

1. **See it:** window, model view, open `.glb`, a first Snelly.
2. **Paint it:** automatic unwrap, pixel size, pencil, fill, undo, save `.glb`. This is the first useful version. The benchmark and the Blender and Godot checks start here.
3. **Make it minibrush:** the full retro interface, palette ramps and colour picker.
4. **Finish the look:** lighten, darken, dither, auto shade, line, mirror.
5. **Fix the unwrap:** paint on the map, cut, join, move.
6. **Update it:** Reload model, and the game lighting switch.
7. **Round it off:** OBJ, recovery copy, the final Snelly.

Paint carry-over is part of step 2, because the pixel size slider needs it.

## Left to the builder

The unwrapping method, internal data structures, how undo is stored, exact spacing and timing in the interface, how new ramp shades are generated, and wording of messages (short, plain and friendly).

## Later

FBX, stamps, importing palettes, transparency, animation preview, macOS.
