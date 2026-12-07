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

## Kuroko

`src/turn_taking_bench/adapters/kuroko.py` runs Kuroko by PatientDesk AI (Spero), https://huggingface.co/cloud0day3/kuroko. Its weights and its one-step ONNX export (`onnx/kuroko-stream.onnx`, fetched by `turn-taking-bench setup kuroko`, not redistributed here) are released under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). The adapter's streaming loop follows the model card's "One step at a time" example; its decision rules are implemented from Spero's write-up (https://spero.audio/blog/kuroko), which takes them from p99lab's turn-1-mini (https://github.com/P99Lab/turn-1-mini), with the settings of Kuroko's `policy.json`. Silero VAD 6.2.3 (`onnx/silero_vad.onnx`) is by the Silero Team under the MIT licence.
