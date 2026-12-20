# GDS Fly

A first-person 3D GDSII viewer written in Rust, with Vulkan rendering and a Dear ImGui interface.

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
| Tab | Lock or release the cursor |
| Mouse | Look around while locked |
| Left drag | Orbit around the grid in unlocked mode |
| Left Ctrl + drag | Pan across the grid in unlocked mode |
| W, A, S, D | Move horizontally |
| Space / Left Ctrl | Move up / down |
| Shift | Boost speed |
| Scroll wheel | Change speed while locked; zoom while unlocked |

## Technology files

GDS supplies 2D layout geometry. A technology TOML maps its layer/datatype pairs to masks, defines materials, and constructs physical structures from them. The [SKY130 definition](pdk/sky130.toml) shows the supported geometry rules.

The Structures panel controls visibility and explode spacing. Edit the TOML to change geometry or materials; the viewer reloads it when saved. An invalid edit leaves the current scene visible and shows an error.
