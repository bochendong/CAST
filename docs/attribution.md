# Method and dependency attribution

The implementation builds on low-rank adaptation (LoRA), established shared/private multi-task learning, and feature-wise affine modulation (FiLM). The source release does not claim these underlying operations as new inventions. The manuscript discusses their relationship to the molecular assembly architecture.

- Qwen provides the frozen base model and tokenizer.
- Hugging Face Transformers provides the model and Trainer interfaces; PEFT provides LoRA layers and serialization; Accelerate supports the training runtime.
- PyTorch provides tensor computation and automatic differentiation.
- RDKit provides molecular parsing, canonicalization, descriptors, Morgan fingerprints and the contributed synthetic-accessibility scorer.
- NumPy and safetensors provide numerical arrays and tensor serialization.

Third-party components are dependencies, not vendored copies; their respective licenses apply. The main method's controller and experiment interfaces are supplied under this repository's Apache-2.0 license.
