# Patches

`split-prefill-profile-v0.11.1.patch` modifies NVIDIA TensorRT Edge-LLM v0.11.1
(https://github.com/NVIDIA/TensorRT-Edge-LLM), Copyright (c) 2025-2026 NVIDIA
CORPORATION & AFFILIATES, licensed under Apache-2.0. See [LICENSE](LICENSE).

Changed files: `cpp/builder/llmBuilder.h`, `cpp/builder/llmBuilder.cpp` and the
runtime `engineExecutor.cpp`. The patch adds an optional short-prefill
optimization profile.
