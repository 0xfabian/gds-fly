# GDS Fly

A 2D and 3D GDSII viewer written in Rust, with Vulkan rendering and a Dear ImGui interface.

## Run

On Linux, install Rust, GLU, and a Vulkan driver. Pass your GDS file to the viewer:

```sh
cargo run --release -- /path/to/chip.gds
cargo run --release -- /path/to/chip.gds --tech pdk/sky130.toml
```

Without `--tech`, the viewer generates illustrative extrusions for the GDS layer/datatype pairs. You can save that generated technology definition, edit it, and load it again:

```sh
cargo run --release -- /path/to/chip.gds --save-tech /path/to/chip-tech.toml
cargo run --release -- /path/to/chip.gds --tech /path/to/chip-tech.toml
```

| Input | Action |
| --- | --- |
| Tab | Switch between FPS and orbit in 3D |
| T | Animate between 3D and grid-aligned 2D |
| Mouse | Look around while locked |
| Left drag | Orbit around the grid in unlocked mode |
| Left Ctrl + drag | Pan across the grid in unlocked mode |
| Left drag in 2D | Pan without rotating |
| W, A, S, D | Move horizontally |
| Space / Left Ctrl | Move up / down |
| Shift | Boost speed |
| Scroll wheel | Change speed while locked; zoom while unlocked |

In 2D, the wheel zooms the orthographic view and adjusts camera height to match. Leaving 2D keeps that position and smoothly changes only the projection to perspective. The cursor is always unlocked on return to 3D.

## Technology files

GDS supplies 2D layout geometry. A technology TOML maps its layer/datatype pairs to masks, defines materials, and constructs physical structures from them. The [SKY130 definition](pdk/sky130.toml) shows the supported geometry rules.

The Structures panel controls visibility and explode spacing. Edit the TOML to change geometry or materials; the viewer reloads it when saved. An invalid edit leaves the current scene visible and shows an error.
