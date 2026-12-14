#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
frames=("$project/data/guitar/frames/"*.png)
if [[ "${1:-}" == "--single-note" ]]; then
    frames=("$project/data/guitar/frames/"1[123]_*.png)
    shift
fi
hamer=${1:-"$HOME/hamer"}
hamer_python=${HAMER_PYTHON:-"$HOME/miniforge3/envs/hamer/bin/python"}
method="$project/outputs/hamer"

if [[ ! -x "$hamer_python" ]]; then
    printf 'HaMeR Python not found at %s. Set HAMER_PYTHON to the absolute path to the Linux environment Python.\n' \
        "$hamer_python" >&2
    exit 1
fi

export PYGLET_HEADLESS=true
export PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless

"$hamer_python" -c 'import cv2, torch; print(f"HaMeR Python ready (CUDA available: {torch.cuda.is_available()})")'

failed=0
for image in "${frames[@]}"; do
    filename=${image##*/}
    frame=${filename%.png}
    if [[ "$frame" == "06_Empty_fretboard" ]]; then
        continue
    fi
    sample="$method/$frame"
    raw="$sample/raw"
    if [[ ! -s "$sample/fretboard.json" ]]; then
        printf 'Missing fretboard fit for %s\n' "$frame" >&2
        failed=1
        continue
    fi
    if [[ -s "$sample/baseline_hand.json" && -s "$sample/pilot_overlay.png" ]]; then
        printf 'Already exported %s\n' "$frame"
        continue
    fi
    printf 'Processing %s\n' "$frame"
    meshes=("$raw"/"${frame}"_*.obj)
    if (( ${#meshes[@]} == 0 )); then
        if ! (
            cd "$hamer" &&
            "$hamer_python" demo.py --img_folder "$project/data/guitar/frames" \
                --file_type "$filename" --out_folder "$raw" \
                --body_detector regnety --full_frame --save_mesh
        ); then
            printf 'HaMeR failed for %s\n' "$frame" >&2
            failed=1
            continue
        fi
    fi
    meshes=("$raw"/"${frame}"_*.obj)
    if (( ${#meshes[@]} != 1 )); then
        printf '%s has %s meshes. Identify the fretting hand before registering.\n' \
            "$frame" "${#meshes[@]}" >&2
        failed=1
        continue
    fi

    if ! (
        cd "$project" &&
        "$hamer_python" scripts/register_pilot_hand.py \
            --image "$image" --mesh "${meshes[0]}" \
            --calibration "$method/camera.json" --fretboard "$sample/fretboard.json" \
            --output "$sample"
    ); then
        failed=1
    fi
done

exit "$failed"
