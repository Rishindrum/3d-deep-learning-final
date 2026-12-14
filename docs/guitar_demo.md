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
