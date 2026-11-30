# H3 engine (native)

Standalone C++20/CUDA engine for MiniMax-H3 video and image generation.

| GPU | compute capability | status |
|---|---|---|
| RTX 3090 | 8.6 | tested |
| RTX 4090 | 8.9 | tested |
| RTX 5090 | 12.0 | built, expected to work, untested (no hardware) |

The engine prints the same status when it opens (`gpu cc=… sms=… fp8=… support=…`).

Build and run the CPU tests in one command (CUDA ≥ 12.8, CMake ≥ 3.28, Ninja, g++ ≥ 13 or MSVC 2022):

    cmake --workflow --preset dev

GPU tests (`l0`, `l1`):

    ctest --test-dir build/dev -L l0 --output-on-failure
    ctest --test-dir build/dev -L l1 --output-on-failure

Tests that need captured fixtures read `$H3_DATA` and `$H3_MODELS` and report "skipped" when missing. Single-GPU builds: presets `sm86`, `sm89`, `sm120`.

Render: `tela render --ref sheet.png --ref guide.mp4 --prompt @prompt.txt --models "$H3_MODELS" -o out.mp4`.
