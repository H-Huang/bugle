# Third-Party Notices & Model Attributions

Bugle bundles permissive open-source native libraries and downloads optional on-device machine-learning models directly to the user's machine. Each shipped component and default/recommended model below uses a permissive open-source license allowing commercial and non-commercial use.

## On-Device ML Models & Datasets

| Component | Source Repository | License | Attribution |
| --- | --- | --- | --- |
| **NVIDIA Parakeet TDT 0.6B v2 (ONNX)** *(default local English speech model)* | `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2` / `https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx` | CC BY 4.0 | NVIDIA NeMo team (Parakeet TDT 0.6B v2 weights) & Ilya Stupakov (`istupakov/parakeet-tdt-0.6b-v2-onnx` INT8 ONNX export) |
| **Whisper (GGML)** *(optional multilingual speech model)* | `https://github.com/ggml-org/whisper.cpp` / `https://huggingface.co/ggerganov/whisper.cpp` | MIT | OpenAI Whisper weights converted by Georgi Gerganov and whisper.cpp contributors |
| **Silero VAD (GGML)** | `https://github.com/snakers4/silero-vad` / `https://huggingface.co/ggml-org/whisper-vad` | MIT | Silero Team & ggml-org contributors |
| **CAM++ Speaker Embedding** | `https://github.com/modelscope/3D-Speaker` / `https://huggingface.co/aufklarer/CamPlusPlus-Speaker-CoreML` | Apache-2.0 | Alibaba DAMO Academy 3D-Speaker team & CoreML conversion contributors |
| **Pipecat Smart Turn** | `https://github.com/pipecat-ai/smart-turn` / `https://huggingface.co/pipecat-ai/smart-turn-v3` | BSD-2-Clause | Daily / Pipecat AI contributors |
| **Qwen3.5 (GGUF)** *(built-in on-device local LLM: 0.8B / 2B / 4B)* | `https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF` / `https://huggingface.co/unsloth/Qwen3.5-2B-GGUF` / `https://huggingface.co/unsloth/Qwen3.5-4B-GGUF` / `https://huggingface.co/Qwen` | Apache-2.0 | Qwen Team, Alibaba Cloud (GGUF quantization by Unsloth) |
| **Qwen3.5 (2B / 4B) & Qwen3-VL 4B** *(default Ollama recommendations)* | `https://huggingface.co/Qwen/Qwen3.5-4B` / `https://huggingface.co/Qwen/Qwen3.5-2B` / `https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct` | Apache-2.0 | Qwen Team, Alibaba Cloud |
| **LibriSpeech ASR Corpus** *(dev/test-only audio fixtures, not shipped in app binary)* | `https://www.openslr.org/12/` | CC BY 4.0 | Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur |
| **Kokoro-82M / kokoro-onnx** *(dev/test-only multi-voice fixtures, not shipped in app binary)* | `https://huggingface.co/hexgrad/Kokoro-82M` / `https://github.com/thewh1teagle/kokoro-onnx` | Apache-2.0 / MIT | hexgrad (Kokoro-82M weights) & thewh1teagle (kokoro-onnx wrapper) |

## Bundled Native & Transitive Libraries

| Component | Source Repository | License | Notes |
| --- | --- | --- | --- |
| **Microsoft ONNX Runtime (`ort` / `ort-sys`)** | `https://github.com/microsoft/onnxruntime` / `https://github.com/pykeio/ort` | MIT / Apache-2.0 | Prebuilt ONNX Runtime binaries linked into desktop builds |
| **whisper.cpp (`whisper-rs` / `whisper-rs-sys`)** | `https://github.com/ggml-org/whisper.cpp` / `https://github.com/tazz4843/whisper-rs` | MIT / Unlicense | Local Whisper inference engine |
| **llama.cpp (`llama-cpp-2` / `llama-cpp-sys-2`)** | `https://github.com/ggml-org/llama.cpp` / `https://github.com/utilityai/llama-cpp-rs` | MIT / Apache-2.0 | Isolated `bugle-llm` local LLM inference worker |
| **SQLite (`rusqlite` bundled)** | `https://www.sqlite.org/` / `https://github.com/rusqlite/rusqlite` | Public Domain / MIT | Local `memory.db` storage & FTS5 search |
| **ring** | `https://github.com/briansmith/ring` | ISC / Apache-2.0 / OpenSSL-legacy | Cryptographic primitives for `rustls` TLS |
| **MPL-2.0 Rust crates** (`option-ext`, `cssparser`, `cssparser-macros`, `dtoa-short`, `selectors`) | `https://crates.io/` (exact versions pinned in `Cargo.lock`) | MPL-2.0 | Unmodified upstream crates included under MPL-2.0 §3.3 ("Larger Works"); source code is available via crates.io and `Cargo.lock` |
| **Python Personal LoRA CLI (`tools/whisper-lora`, optional local tool)** | `https://github.com/bastibe/python-soundfile` / `https://github.com/libsndfile/libsndfile` | BSD-3-Clause / LGPL-2.1+ (dynamic) | Not bundled in the desktop binary; when installed locally, `soundfile` dynamically loads `libsndfile` (LGPL-2.1+) and `tqdm` (MPL-2.0 / MIT) |

## License Notes

- **MIT License:** Permission is granted, free of charge, to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software and model weights, subject to retaining the original copyright and permission notices from each upstream repository.
- **Apache License 2.0:** Licensed under the Apache License, Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`). Upstream NOTICE and license files are hosted in each respective repository.
- **BSD 2-Clause License:** Redistribution and use in source and binary forms, with or without modification, are permitted provided that the upstream copyright notice and disclaimer are retained (`https://opensource.org/license/bsd-2-clause`).
- **CC BY 4.0:** Creative Commons Attribution 4.0 International (`https://creativecommons.org/licenses/by/4.0/`), covering NVIDIA Parakeet TDT 0.6B v2 model weights (downloaded on demand by the user) and repository test fixtures in `apps/desktop/src-tauri/tests/fixtures/`. Local on-device LoRA overlays produced by a user stay on their device; if redistributed, CC BY 4.0 requires attribution and indicating modifications.
- **MPL-2.0:** Mozilla Public License 2.0 (`https://www.mozilla.org/en-US/MPL/2.0/`). Transitive unmodified crates remain licensed under MPL-2.0; source for every pinned version is listed in `Cargo.lock`.
