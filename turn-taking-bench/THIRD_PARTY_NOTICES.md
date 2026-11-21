# Third-party notices

## TurnBench

`src/turn_taking_bench/adapters/rms_vad.py` and `src/turn_taking_bench/adapters/smart_turn_v3.py` are ports of baseline code from TurnBench (https://github.com/SesameAILabs/turnbench), used under the MIT licence:

```
MIT License

Copyright (c) 2026 Freeman Jiang, Ramon Sanabria, Soham Deshmukh, Bandhav Veluri, Simon Michael Vuch Williams, Elliott K. Suen, Garreth Lee, Kevin Yoonho Choi, Takuya Umeki, Riku Kubo, Sathvik Udupa, Chien-yu Huang, Shih-Yun Shan Kuan, Zhuoyan Tao, Satyapriya Krishna, Sefik Emre Eskimez, Yu Tsao, Hung-yi Lee, Shinji Watanabe

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

## LiveKit Agents

`src/turn_taking_bench/adapters/livekit_turn.py` ports the VAD window loop of `livekit/agents/inference/vad.py` and follows the end-of-turn rule of `livekit/agents/voice/audio_recognition.py` from LiveKit Agents 1.8.13 (https://github.com/livekit/agents), Copyright 2026 LiveKit, Inc., used under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

The turn detector and VAD weights are not in this repository. They ship in the `livekit-local-inference` package, which the optional `livekit-turn` extra installs, under the LiveKit Model License (the package's `MODEL_LICENSE`).
