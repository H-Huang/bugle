# Third-Party Notices & Model Attributions

Computer HUD downloads and executes optional on-device machine-learning models on the user's machine. Each model below is licensed under a permissive open-source license allowing commercial and non-commercial use.

| Component | Source Repository | License | Attribution |
| --- | --- | --- | --- |
| **NVIDIA Parakeet TDT 0.6B v2 (ONNX)** *(default local speech model)* | `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2` / `https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx` | CC BY 4.0 | NVIDIA NeMo team (Parakeet TDT 0.6B v2 weights) & Ilya Stupakov (`istupakov/parakeet-tdt-0.6b-v2-onnx` INT8 ONNX export) |
| **Whisper (GGML)** *(optional multilingual speech model)* | `https://github.com/ggml-org/whisper.cpp` / `https://huggingface.co/ggerganov/whisper.cpp` | MIT | OpenAI Whisper weights converted by Georgi Gerganov and whisper.cpp contributors |
| **Silero VAD (GGML)** | `https://github.com/snakers4/silero-vad` / `https://huggingface.co/ggml-org/whisper-vad` | MIT | Silero Team & ggml-org contributors |
| **CAM++ Speaker Embedding** | `https://github.com/modelscope/3D-Speaker` / `https://huggingface.co/aufklarer/CamPlusPlus-Speaker-CoreML` | Apache-2.0 | Alibaba DAMO Academy 3D-Speaker team & CoreML conversion contributors |
| **Pipecat Smart Turn v3** | `https://github.com/pipecat-ai/smart-turn` / `https://huggingface.co/pipecat-ai/smart-turn-v3` | BSD-2-Clause | Daily / Pipecat AI contributors |
| **Qwen3.5 (GGUF)** (built-in on-device local LLM: 0.8B / 2B / 4B) | `https://huggingface.co/unsloth/Qwen3.5-4B-GGUF` / `https://huggingface.co/Qwen` | Apache-2.0 | Qwen Team, Alibaba Cloud (GGUF quantization by Unsloth) |
| **Qwen2.5-VL 7B** (default Ollama watcher recommendation) | `https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct` | Apache-2.0 | Qwen Team, Alibaba Cloud |
| **llama.cpp / llama-cpp-2** (isolated local LLM inference worker) | `https://github.com/ggml-org/llama.cpp` / `https://github.com/utilityai/llama-cpp-rs` | MIT / Apache-2.0 | Georgi Gerganov, llama.cpp contributors, and utilityai/llama-cpp-rs contributors |
| **LibriSpeech ASR Corpus** (dev/test-only audio fixtures, not shipped in app binary) | `https://www.openslr.org/12/` | CC BY 4.0 | Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur |
| **Kokoro-82M / kokoro-onnx** (dev/test-only multi-voice fixtures, not shipped in app binary) | `https://huggingface.co/hexgrad/Kokoro-82M` / `https://github.com/thewh1teagle/kokoro-onnx` | Apache-2.0 / MIT | hexgrad (Kokoro-82M weights) & thewh1teagle (kokoro-onnx wrapper) |

## License Notes

- **MIT License:** Permission is granted, free of charge, to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software and model weights, subject to retaining the original copyright and permission notices from each upstream repository.
- **Apache License 2.0:** Licensed under the Apache License, Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`). Upstream NOTICE and license files are hosted in each respective repository.
- **BSD 2-Clause License:** Redistribution and use in source and binary forms, with or without modification, are permitted provided that the upstream copyright notice and disclaimer are retained (`https://opensource.org/license/bsd-2-clause`).
- **CC BY 4.0:** Creative Commons Attribution 4.0 International (`https://creativecommons.org/licenses/by/4.0/`), covering NVIDIA Parakeet TDT 0.6B v2 model weights (downloaded on demand by the user) and repository test fixtures in `apps/desktop/src-tauri/tests/fixtures/`.
