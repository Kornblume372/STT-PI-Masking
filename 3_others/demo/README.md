# Transcript masking demo

A static page that plays three short utterances of one call and types their transcripts into two panels at the pace of the audio: **Baseline rule** on the left, **Our filter** on the right. Masked text is covered by a dark bar with a small tag naming the rule that caught it. Personal information left readable is shown in red, and the **Still readable** count in each panel title goes up when it appears.

## Open it

Open `demo.html` in Chrome or Edge, or serve the folder from any web server; all references are relative.

| Key | Action |
|---|---|
| Space, Enter, Right (or the Play button) | Start sound and typing |
| R | Play again from the start |
| F | Full screen on or off |

The page scales to fill the window. Add `?state=end` to the address to show the final frame without playback.

## Files

| File | What it is |
|---|---|
| `demo.html` | The page |
| `demo_player.js` | The player: builds the two panels, types the text at the pace of the audio, counts what stays readable |
| `demo_data.js` | The three utterances: transcript text, masks and tags of each side, the personal data left readable, and audio lengths |
| `audio/clip1.wav`, `clip2.wav`, `clip3.wav` | The three utterances (8 kHz mono; level raised for playback) |
| `fonts/` | Pretendard Regular, SemiBold and Bold, with the licence `OFL.txt` |

## Source

The clips and their transcripts come from the AI Hub counselling speech dataset ([dataSetSn=100](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=100)), built in a project of the National Information Society Agency of Korea (NIA), and are included for illustration. The dataset itself is not redistributed here; download it from AI Hub. Names, addresses and numbers in it are fictional. The transcripts are the output of the Transcribe 2 speech-to-text model.
