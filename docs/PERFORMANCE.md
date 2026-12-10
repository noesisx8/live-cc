# Live caption performance update

Live-CC prioritizes final captions when speech arrives faster than Whisper can decode it. The floating overlay stays responsive when you stop or restart capture, and Copy and Save TXT retain the full session even after the visible caption history fills.

## What changed

- **Final captions take priority.** Waiting previews share one slot. A newer preview replaces the previous one, and a queued final takes the next inference turn. A decode already in progress can finish before the final runs.
- **Overload is visible.** The capture queue holds about half a second of incoming audio. The final queue holds up to eight pending captions and skips jobs that have waited over three seconds. If audio frames or a final are skipped, the overlay displays **Caption gap** for the rest of the run. Speech segmentation restarts at an audio discontinuity so the segments on either side stay distinct.
- **Stop and Start stay responsive.** Stop requests capture shutdown in the background. If you start again while cleanup or inference is still in progress, the new capture waits for the old one to finish. Results from the previous run cannot appear in the new run.
- **Long sessions update incrementally.** The overlay displays the most recent 250 final captions. Appending one final removes the oldest visible block when necessary. Copy and Save TXT include every final caption retained in the session, until you clear the captions or close the app.

## Live playback results

A manual check used YouTube desktop audio, the **Small** model, and English translation. Mandarin news and fast conversational Spanish both produced translations with a short perceived delay. In both clips, Stop followed by Start during speech resumed translation promptly. Pin, Overlay mode, and opacity worked in the same check.

| Model | Observation |
| --- | --- |
| Small | Both playback tests and mid-speech restarts succeeded. |
| Medium | The model failed in the manual test. The error and cause have yet to be determined. |
| Tiny | Translation was inconsistent in the manual test. |

These are observations from one test setup. The delay was judged during playback. Native macOS capture and CUDA timing were outside this manual check.

## Reproduce the playback check

Run the following from the project folder. Portable mode keeps settings, models, and saved transcripts there.

```bash
./run.sh --portable --model small
```

1. Choose the desktop audio source, set the language to **Auto-detect**, and select **Translate → EN (+ Original)**.
2. Start playback of a spoken-language video. Confirm that English captions appear and the original text is visible when enabled.
3. While the speaker is talking, click **Stop**, then **Start**. Confirm that the controls remain responsive and captions resume after capture is ready.
4. Toggle **Pin** and **Overlay**, change the opacity, and try **Copy** or **Save TXT**.

See the [Linux guide](LINUX.md) or [macOS guide](MACOS.md) for platform setup and audio permissions.
