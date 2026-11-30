#!/usr/bin/env bash
# Set the recording and presentation paths to one completed episode.
python tools/physical_video.py --recording runs/physical-tasks/button/recording.rrd --video runs/physical-tasks/presentation/button/seed-000007-success-closeup.mp4 --overview runs/physical-tasks/presentation/button/seed-000007-success-scene.mp4 --kind button --output runs/physical-tasks/videos/button.mp4 --episode 0 --crf 16 --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
