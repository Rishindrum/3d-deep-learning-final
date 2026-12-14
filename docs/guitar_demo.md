# Guitar reconstruction demo

The demo uses three single-note frames extracted from the team's original `IMG_1456.MOV` recording at 71.3, 76.2 and 80.7 seconds. Each cut shows the source crop and two views from exactly the same side angle. The blue mesh is the registered HaMeR baseline. The green mesh uses the estimated guitar geometry. Gold marks the candidate string segment and the distance from the same fingertip to that segment. The audio is a synthesized pluck at the pitch implied by the refined string and fret. The source movie and its audio were unavailable in this checkout, so playback holds the three actual source images and cuts between them.

![Source photo, HaMeR and refined side views on the third note](guitar_demo_preview.jpg)

## What changes

For a known isolated fretted note, choose the finger and fret interval nearest the visible HaMeR fingertip observations in the image. Find a regularized depth displacement along that fingertip's camera ray toward the finite segment, capped at 40 mm. Apply one uniform scale about the camera center to the entire mesh. This changes metric hand size but preserves relative edge lengths, angles and every distorted image projection. Contact labels and pitches are used after inference for evaluation and playback. The automatic readout selects the nearest 3D fingertip and segment from each finished pose using all five fingertips.

| Source frame | HaMeR readout | Refined readout | Selected tip-to-segment gap |
|---|---|---|---:|
| 71.3 s | Thumb, S1 F1 | **Index, S1 F1** | 31.74 → 3.20 mm |
| 76.2 s | Thumb, S1 F3 | **Index, S1 F3** | 23.64 → 0.86 mm |
| 80.7 s | Thumb, S1 F2 | **Index, S1 F2** | 46.18 → 6.35 mm |

The new fit and the original local optimizer both score 3/3. The unchanged pose's 3D readout scores 0/3. The starting 2D candidate already agrees with all three labels, so the improvement is that the final 3D pose supports that candidate. The original optimizer achieved smaller estimated gaps of 0.07–0.34 mm and moved some fingertip pixels by up to 53.14 px across these frames. The scale fit keeps the projection fixed and changes all edge lengths equally by 8.6–13.8%. The baseline and refined readouts agree on pitch for these frames and differ on the playing finger. The photos supply visual finger/string/fret labels, while the metric segment gap is a geometry diagnostic.

On 600 fresh simulated isolated guitar contacts, median true active-tip error changed from 32.09 to 17.80 mm. The same automatic 3D readout rose from 20.0% to 24.3%, while 23.0% of tips worsened by more than 2 mm. This version assumes a fretted single-note event was already identified. It does not detect hovers, open notes, chords or track contacts across a video. The tentative pilot is available as an optional failure example. [Metrics](guitar_demo_metrics.json)

## Generate the demo

Use the project's Python dependencies plus Matplotlib and an FFmpeg build with libx264 and AAC. The renderer writes three PNG cards, an H.264 MP4, the metrics, and the synthesized WAV in the ignored `runs/guitar_demo/` directory.

```bash
MPLBACKEND=Agg python scripts/run_guitar_demo.py --ffmpeg /usr/bin/ffmpeg
```

Use `--silent` for playback without tone synthesis. Use `--samples 01_Pilot_index 11_String_1_fret_1 12_String_1_fret_3 13_String_1_fret_2` to include the tentative pilot. Put a copy of the original source recording under `data/guitar/` if it becomes available. For a continuous melody, run HaMeR and fretboard tracking on the source frames of a take with separated notes. Keep the original audio for playback and use independently checked notes and finger contacts to score the two poses.

## Continuous performance with source audio

Start with a single continuous take filmed with its original audio. Keep the camera and neck reasonably steady. A melody fretted one note at a time works with the current detector. If testing fretted finger accuracy, use a fingering without open strings so each scored note has a fretting digit. Use the camera calibration for the take's actual lens, orientation and image dimensions. The existing calibration applies to the original recording setup.

The continuous renderer uses one clock for decoded source frames, source audio and predicted notes. It shows the untrimmed frame interval at the selected output rate, reads both poses on the same frames, and plays the original audio from that interval. It marks frames with missing hand or fretboard exports. The note strip uses estimates from the recorded waveform. It allows repeated pitches to become separate notes when a fresh attack is detected. Open strings, overlapping notes, missed attacks and noisy recordings can cause attribution errors. For quantitative results, check the note, finger and fret against separate labels.

1. Prepare the song and note timeline. Optionally trim a known section with `--start` and `--duration` in source seconds.

   ```bash
   python scripts/run_guitar_song.py prepare data/guitar/take.mov runs/guitar_song --fps 24
   ```

2. Create a seed fretboard export on a prepared frame where the strings and fret wires are visible. The landmark format is illustrated by the [pilot annotation](pilot_fretboard_landmarks.json). Use the prepared frame's PNG name as the sample ID. The existing fretboard registrar accepts `--frame-dir runs/guitar_song/frames`. Track from the seed frame through the take. The following command uses frame zero and the original camera calibration for illustration.

   ```bash
   python scripts/track_song_fretboard.py runs/guitar_song outputs/hamer/camera.json runs/guitar_song/seed/fretboard.json 0 runs/guitar_song/poses
   ```

3. Run [HaMeR's batch inference](https://github.com/geopavlakos/hamer/blob/main/demo.py) from its checkout. Set the image and output folders to the full paths of `runs/guitar_song/frames` and `runs/guitar_song/raw` and use `--file_type '*.png' --body_detector regnety --save_mesh`. Register the exports. The selector identifies the hand closest to the visible fretboard and leaves ambiguous frames pending.

   ```bash
   python scripts/register_song_hands.py runs/guitar_song runs/guitar_song/raw outputs/hamer/camera.json runs/guitar_song/poses
   ```

4. Render the comparison. The output is an H.264 MP4 with AAC source audio and a JSON file containing the time, estimated pitch and common pose readout for each frame.

   ```bash
   MPLBACKEND=Agg python scripts/run_guitar_song.py render runs/guitar_song runs/guitar_song/poses outputs/hamer/camera.json runs/guitar_song/performance.mp4
   ```

The integration check used 24 numbered frames, a known synthetic soundtrack and one missing pose. The rendered video retained all 24 frames and its decoded audio had zero sample lag against the input in each of three windows. The four test notes, including consecutive notes of the same pitch, were detected within 10 ms of their generated attacks. A separate translated nine-frame image check exercised board tracking and mesh registration. These checks validate the video assembly and clock handling. A full real melody and its accuracy remain unmeasured.
