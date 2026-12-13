# Project instructions

Read [TEAM_HANDOFF.md](TEAM_HANDOFF.md), [README.md](README.md), and [PRESENTATION_PLAN.md](PRESENTATION_PLAN.md) before implementing a workstream. The handoff gives the branch assignments, starter prompts, shared pilot interface, and acceptance checks. Use the current branch or the user’s requested workstream to identify your assignment.

For pilot integration, look in `outputs/hamer/01_Pilot_index/` for `baseline_hand.json` and `fretboard.json`, and use `outputs/hamer/camera.json`. The frame itself is in `data/guitar/frames/`. The pilot outputs are tracked with the project. A frame directory without both JSON files is pending. Use the original PNG filename as the sample ID and its stem as the output directory name. See [the pilot exchange](TEAM_HANDOFF.md#pilot-exchange) for field meanings and where to write each team's outputs.

Keep changes scoped to the assigned workstream. Preserve frame filenames. Track selected handoff outputs. Keep original videos, archives, model weights, and local diagnostic runs outside Git. Keep manually verified contact labels out of the optimizer. Synthetic examples and placeholder predictions must be labeled as such.
