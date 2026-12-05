# Swing Coach

A phone video of a baseball swing goes in. A skeleton, a few mechanics, and three cues come out.

[![CI](https://github.com/scojack52/swing-coach/actions/workflows/ci.yml/badge.svg)](https://github.com/scojack52/swing-coach/actions/workflows/ci.yml)

Swing Coach runs on your machine. It finds the hitter in each frame, measures the stride, the head, the order of the hips and shoulders, and the path of the hands, then draws that on the video. If you ask, it sends four stills and those numbers to a vision-capable Grok model and gets back exactly three cues, each with a drill, written for a youth or high-school player.

Scott Jackson built it as a second set of eyes for the swings in his own backyard. It is a coaching aid. It is not a biomechanics lab, and it is not a recruiting report.

The repository has no footage of kids. The pictures below are a diagram the app draws itself.

![Synthetic contact frame, with the skeleton and a quiet-head circle](docs/steady-contact.jpg)

*A solid demo swing at contact. The red circle is the usual limit on how far the nose should wander. This head stayed inside it.*

## Built with Grok

Grok writes the words. The measurements stay local, so the report has numbers to stand on.

1. The video is decoded on this machine with ffmpeg. [MediaPipe's Pose Landmarker](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) (the lite model, Apache-2.0) returns 33 body landmarks per frame. The depth channel is thrown away. A phone's depth guess is too noisy to coach from.
2. `swingcoach/metrics.py` turns those landmarks into stride, hip-shoulder separation, head movement, a hand-path angle, the rear elbow at the load, and the timing of load, stride, contact, and finish. The bands live in `swingcoach/ideal.py`. They are coaching heuristics for a youth or high-school hitter, not lab norms, and they are meant to be edited.
3. `swingcoach/overlay.py` draws the skeleton, a phase label, and two comparisons: a circle around where the head started, and tick marks for a short stride and a usual stride.
4. `swingcoach/grok_coach.py` sends the metric JSON and four JPEG stills (load, stride, contact, finish) to xAI's OpenAI-compatible chat completions API:

   `POST https://api.x.ai/v1/chat/completions`

   The key is the `XAI_API_KEY` environment variable. The model defaults to `grok-4.7`, which accepts images. Override the model with `XAI_MODEL` or the base URL with `XAI_BASE_URL`. Images are sent as `data:image/jpeg;base64,...` URLs with `detail` set to `auto`. The video itself is never uploaded.

5. The prompt tells Grok to coach a player about 10 to 18 years old, to trust the numbers over a hunch from the pictures, to skip any measurement this camera angle could not see, and to return JSON with exactly three cues. Each cue has what we saw, a sentence the player can say to themselves, and a drill that needs a bat, a ball or a tee, and a backyard or a cage.
6. The reply is parsed and checked. If it is not three complete cues, Swing Coach asks once more. If that fails, the page keeps the local notes and shows the error. It does not invent a Grok report.

Tests never call xAI. They use a fake HTTP transport. This repository was also written with Grok as the coding assistant, for an application to xAI's Grok for Builders program. The coaching report is the part that calls the Grok API when you run it.

## How it fits together

```mermaid
flowchart TD
  subgraph localMachine [On this machine]
    video[Phone video or the synthetic demo]
    ffmpeg[ffmpeg: upright, 15 fps, at most 8 seconds]
    pose[MediaPipe Pose Landmarker]
    metrics[Phases and swing metrics]
    overlay[Skeleton, head circle, stride ticks]
    video --> ffmpeg --> pose --> metrics --> overlay
  end
  overlay --> stills[Four JPEG stills]
  metrics --> grok[Grok vision model]
  stills --> grok
  grok --> report[Three cues, each with a drill]
```

The demo skips MediaPipe on purpose. The diagram is drawn from known landmarks, so the numbers in the sample below are exact. A real upload always goes through the pose model. The same metric code runs either way.

## What it measures

Distances are in pixels, then divided by the torso (mid-shoulders to mid-hips). A stride of 1.0 means the front foot traveled about one torso length. That cancels out how far the phone was from the hitter, as long as the whole body is in the frame.

| Measurement | Usual range | Plain meaning |
| --- | --- | --- |
| Stride length | 0.40 to 1.10 torsos | A short, balanced step. Longer often drags the head. |
| Hips ahead of shoulders | 0.08 to 0.55 | How much the hips opened before the shoulders, from how their width changes. Zero means they opened together. |
| Hip lead | 0 to 340 ms | Time from the hips starting to open to the shoulders starting to open. |
| Head movement | 0.22 torsos or under, stance through contact | The nose should stay put while the hitter is seeing the ball. |
| Hand path | -8° to 22° | Slope of the hands into contact. Level to slightly up. The bat is not tracked. |
| Rear elbow at the load | 70° to 140° | 180° is a straight arm. Straight early usually means the hands cast. |
| Hands at the slot | 0.05 to 0.60 torsos from the chest | Halfway from the stride landing to contact. Far means the hands left early. |

A front view barely changes hip and shoulder width, so separation and hip lead are left as "unclear" instead of being invented. Side view, from the open side, is the angle these cues are built for. For a right-handed hitter that is the first-base side. For a left-handed hitter, the third-base side.

Phases:

- **Load** is the frame before contact where the hands are furthest back.
- **Stride** is the landing of the front foot, after a real leg lift.
- **Contact** is the frame where the hands travel farthest in a single frame.
- **Finish** is the first moment after that where the hands have clearly slowed down.

## Setup

Python 3.11 or newer, ffmpeg, and on Ubuntu or Debian the small graphics libraries MediaPipe loads.

```bash
sudo apt install ffmpeg libegl1 libgl1
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Put an xAI API key in `.env` if you want Grok to write the cues. Create one at [console.x.ai](https://console.x.ai). The file is gitignored. `.env.example` ships with the key blank.

```
XAI_API_KEY=
XAI_MODEL=grok-4.7
XAI_BASE_URL=https://api.x.ai/v1
```

Without a key, the app still measures the swing and writes three local notes from the bands. Those notes are templates. They are labeled as local, and they are not a Grok report.

The first real video downloads the pose model, about 6 MB, into `~/.cache/swingcoach/`. It is not committed here.

## Usage

Demo, with no footage at all:

```bash
swingcoach demo
swingcoach demo --pattern lunging
swingcoach demo --grok          # sends the diagram stills to Grok, if a key is set
```

A video you have permission to use:

```bash
swingcoach analyze path/to/swing.mp4 --handedness right --view side
swingcoach analyze path/to/swing.mp4 --no-report
```

Both write a folder, `swingcoach-out/` by default:

```
swingcoach-out/
  metrics.json
  report.json
  report.md
  overlay.mp4
  frames/load.jpg
  frames/stride.jpg
  frames/contact.jpg
  frames/finish.jpg
```

The page:

```bash
swingcoach serve
```

Open http://127.0.0.1:8000 . It binds to localhost. Drop in a clip, or run either demo. "Ask Grok" is checked only when a key is already set, and the page says so before you click.

Exit codes: `0` when the swing was read, `1` when the video or the pose failed, `2` when the measurements were saved but Grok did not return three usable cues.

Tests and lint:

```bash
pytest
ruff check .
ruff format --check .
```

## Demo without footage of kids

Do not put a video of a minor in this repository. `*.mp4`, `*.mov`, and the other common video extensions are gitignored, and `tests/test_hygiene.py` fails if a video file is sitting in the tree.

- Record your own swing, or a consenting adult's, and pass that file to `swingcoach analyze`. Keep it on your machine.
- Or run `swingcoach demo`. It draws a stick-figure hitter from known landmarks. Nothing in that clip is a person.

![Synthetic stride that landed past the usual tick](docs/lunging-stride.jpg)

*The lunging demo. The front foot is past the "usual" tick, and the head has left the circle it started in.*

## Sample output

This is the real output of `swingcoach demo --pattern lunging` with no API key. The source line says local notes on purpose.

| Measurement | Value | Read |
| --- | --- | --- |
| Stride length | 2.41 torsos | Long |
| Hips ahead of shoulders | 0.10 | In range |
| Hip lead | 900 ms | Hands waited |
| Head movement | 1.16 torsos | Busy, toward the pitcher |
| Hand path | -13° | Downhill |
| Rear elbow at the load | 168° | Straight early |
| Hands at the slot | 0.40 torsos | In range |

Load 0.40s, stride 0.73s, contact 1.13s, finish 1.33s.

**1. Quiet head.** The head moved toward the pitcher by 1.16 torsos before contact. Cue: see the ball with a head that stays put. Drill: 8 tee swings without the head sliding toward the pitcher.

**2. Shorten the step.** The front foot traveled 2.41 torsos. Cue: land closer, like you are stepping on a hat. Drill: a hat one shoe-length in front of the back foot, 8 freezes, then 8 tee swings that do not land past it.

**3. Hands don't wait.** The shoulders waited about 900 ms after the hips. Cue: when the hips start, the hands start too. Drill: 8 tee swings at three-quarter speed, one move from the load to contact.

`swingcoach demo` with the steady pattern lands inside every band: stride 0.81, head 0.13, separation 0.37, hand path 8°. The local notes on that one are reminders to keep what already looks sound.

When a key is set, Grok replaces the prose. It is asked for JSON in this shape, and the parser rejects anything else:

```json
{
  "summary": "The step got long and the head went with it, so the hands ended up chopping down. The turn to the finish is worth keeping.",
  "cues": [
    {
      "priority": 1,
      "title": "Shorten the step",
      "what_we_saw": "The front foot traveled a little over two torsos, past the usual short stride.",
      "cue": "Land closer, like you are stepping on a hat.",
      "drill": "Put a hat one shoe-length in front of your back foot. Stride to it and freeze, 8 times. Then hit 8 balls off a tee without landing past the hat."
    },
    {
      "priority": 2,
      "title": "Quiet head",
      "what_we_saw": "The nose slid toward the pitcher by about one torso before contact.",
      "cue": "See the ball with a head that stays put.",
      "drill": "Hit 8 balls off a tee without the head sliding toward the pitcher. A partner can watch the helmet logo."
    },
    {
      "priority": 3,
      "title": "Level the barrel",
      "what_we_saw": "The hands chopped downward into contact, about 13 degrees down.",
      "cue": "Match the ball. Don't chop down at it.",
      "drill": "Set a tee at the middle of the strike zone and hit 8 line drives, not ground balls."
    }
  ]
}
```

That block is an example of the shape, written to match the lunging numbers. A live report is whatever Grok returns for the swing in front of it, after the parser has checked that there are three complete cues.

## Limitations

- One phone camera, in 2D. The bands are heuristics a parent can edit in `ideal.py`, not a published lab standard.
- MediaPipe misses a hitter in bad light, in a baggy top that hides the hips, or when a catcher or a coach is also in the frame. One person, helmet to back foot.
- The bat is not tracked. Hand path, the rear elbow, and how far the hands sit from the chest are proxies.
- Timing is only as fine as the frame rate. After ffmpeg, uploads are read at 15 fps, so one frame is about 67 ms. The demo is 30 fps.
- A clip is cut at 8 seconds and scaled to 640 pixels wide. Film the whole swing, from the stance through the finish, and hold the finish for a moment.
- The report is not medical advice, not an injury screen, and not a ranking of players.
- Grok can misread a still. The prompt tells it to trust the numbers. If the reply is unusable, you still have the measurements.

## Privacy

A youth player's video is sensitive. This tool is for a parent or coach who already has the right to use the clip.

- The full video is processed on your machine. The server binds to `127.0.0.1` and keeps nothing after the response.
- Asking for the Grok report sends four still frames and the numbers to xAI. Those frames show the player. Read [xAI's terms](https://x.ai/) before you send a child's image. If you do not want that, leave "Ask Grok" off, or pass `--no-report`. You still get the overlay and the measurements.
- There is no account and no database.
- Do not commit videos of minors. The gitignore and the tests are there so a phone clip does not land in the history by accident.

## License

[MIT](LICENSE). Copyright 2026 Scott Jackson.

MediaPipe and its pose model are Apache-2.0 and are downloaded, not vendored.
