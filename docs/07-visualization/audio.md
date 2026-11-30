## 16. Inspecting online pouring and audio

`visualization/audio_validation.py` reads the saved particle arrays, cup poses,
audio and metrics produced by `tools/pour_audio.py`. Its offline HTML player
projects recorded particles into the X-Z plane and uses the audio clock for
playback and seeking. It never advances physics or generates sound.

The source-liquid and initial-pool particles have different colors. The cup
outline follows its recorded pose. All listening WAVs share one gain; raw
observations remain unnormalized. The page distinguishes a schematic particle
view from a rendered RGB observation and labels the sub-grid acoustic model.
