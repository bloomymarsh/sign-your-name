# Sign Your Name ✋

**Type your name, then fingerspell it in American Sign Language (ASL) using your webcam.**
A browser game that uses hand tracking and a custom-trained model to check each letter you sign.

▶️ **Play:** https://bloomymarsh.github.io/sign-your-name/

<img width="1152" height="648" alt="Sign Your Name" src="https://github.com/user-attachments/assets/0c19c5b1-8623-4836-9362-eca3d9095d1d" />


---

## Why I made it

Most people never learn a single sign, and many don't know there's no universal sign language. There are more than 300 of them. Spelling your own name is a small, personal first step. The game also introduces a few of the world's sign languages: ASL, BSL, IPSL, BISINDO, CSL and FSL.

## How it works

```
Webcam → MediaPipe Hand Landmarker → 86-number hand-shape vector → TensorFlow.js classifier → game
```

1. **Hand tracking:** [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 points on your hand in each video frame.
2. **Features:** the points are normalised into a fixed-length vector (see `training/MODEL_ASSET_MANIFEST.md`).
3. **Classifier:** a small neural network I trained on the [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) predicts which letter you're signing.
4. **Feedback:** the game tells you when you've got it, when it sees a different letter, when you're close, and when it's skipping a tricky letter after 10 seconds.

**Privacy:** everything runs in your browser. Video is never recorded or uploaded.

## What's in this repository

| Path | What it is |
|---|---|
| `index.html`, `app.js` | The whole game. Plain HTML, CSS and JavaScript, no build step |
| `models/asl/` | The trained ASL model (TensorFlow.js format) |
| `models/bisindo/` | An experimental BISINDO (Indonesian Sign Language) model, not yet enabled in the game |
| `guides/` | Hand-shape guide images for each letter |
| `training/` | The Kaggle notebook and script used to extract landmarks and train the model |

## Run it locally

Webcams need a secure page, so open it through a local server rather than double-clicking the file:

```bash
python3 -m http.server 8000
# then open http://localhost:8000
```

## Built with

MediaPipe Tasks Vision · TensorFlow.js · Kaggle Notebooks · plain HTML/CSS/JavaScript

## Credits

- Training data: [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) on Kaggle
- Hand tracking: Google MediaPipe
- Handwritten font: Playwrite NZ (Google Fonts)

Made by Marsha Fabiola.
