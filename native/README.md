# H3 engine (native)

Standalone C++20/CUDA engine for MiniMax-H3 reference-to-video. Design: `../DESIGN.md`. Rules: `../DESIGN-RULES.md`.

| GPU | compute capability | status |
|---|---|---|
| RTX 3090 | 8.6 | tested |
| RTX 4090 | 8.9 | tested |
| RTX 5090 | 12.0 | built, expected to work, untested (no hardware) |

The engine prints the same status when it opens (`gpu cc=… sms=… fp8=… support=…`).

Build and run the CPU tests, in one command, on any of these GPUs (CUDA 13.4, CMake ≥ 3.28, Ninja, g++ ≥ 13 found automatically):

    cmake --workflow --preset dev

The GPU tests (labels `l0`, `l1`) run only inside a hold, under the machine's GPU lock: `gpu-run <id> <label> -- ctest --test-dir build/dev -L l0` on the 3090, `flock ~/inkling-lab/gpu.lock ctest --test-dir build/dev -L l0` on the 4090.

Tests that need captured data read `$H3_DATA` and report "skipped" with the path when it is missing. Single-GPU builds: presets `sm86`, `sm89`, `sm120`.

Render (round 3): `build/dev/h3 render --guide guide.mp4 --sheet sheet.png --prompt prompt.txt --audio clip.wav --preset presets/default.txt --models <models dir> -o out.mp4`. Round 2: `--request request.safetensors -o latent.safetensors`.
