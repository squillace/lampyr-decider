# Design notes

## Goal

Serve a **decider** on a CPU-only local k3d cluster through Lampyr.

A decider is a model that maps `(state, options)` to a probability distribution over caller-supplied options. TypeSafe's Jev and the open Kev replica are examples. The constraints:

- Each request runs in its own Hyperlight micro-VM.
- No GPU.
- Small enough to fit in a fiber's scratch memory.

## Why an NLI cross-encoder

An NLI model is the cheapest CPU model that behaves like a decider for **arbitrary** labels. It scores "does the state entail this option?" for each option, and a softmax over those scores yields the distribution.

Kev-style LLM deciders (≥0.8B parameters, GGUF) are possible on CPU, but they would need:

- llama.cpp bindings inside the Unikraft guest
- hundreds of MB to several GB of initrd
- seconds per request

The user chose the small int8 ONNX NLI path, and the System One API shape keeps the backend swappable.

## Lampyr choices

| Choice | Reason |
|---|---|
| `application.type: standalone` | We need our own wheels (onnxruntime, tokenizers, numpy), native libraries and model files in the rootfs. The standalone pattern (customer-owned `Dockerfile.rootfs` on top of `hluk-python-rootfs`) is the documented way to do this. |
| Model baked into rootfs | Fibers have no outbound network, and baking makes builds reproducible (pinned revision + sha256). |
| Lazy model load | Fiberd gives a snapshot clone a readiness deadline of 4× a probe clone (minimum 500 ms, cap 5 s). A Python app clones to serving in about 330–440 ms. Loading onnxruntime and the model before `listen` could miss that deadline. `/healthz` never touches the model. |
| `execution.mode: reuse`, `idleTimeout: 60s` | The default is a fresh fiber per request, which would pay the model load on every call. Reuse keeps the warm fiber, but gives up per-request isolation for requests routed to the same fiber. Remove the block if isolation matters more than latency. |
| Single-threaded ORT, no spinning | Fibers are threads of one helper process. Thread-pool behaviour of native wheels inside the guest is unverified, and intra-op threads would compete with other fibers for the 500m CPU limit. |
| `memory: 1Gi` | `resources.memory` becomes the guest scratch size. It must hold the initrd (Python + deps + model, about 120 MB uncompressed), the ORT arena and the request working set. Tune it down after measuring. |
| `snapshotWarmup` not used | `hluk --warm-exec` exists only for handler-mode runtime adapters. Lampyr also states that snapshot creation does not run application preload code. |

## Unverified assumptions

Check these first, roughly in order:

1. **Native wheels in the guest.**
   - ONNX Runtime 1.20.1 aborted at import because the Hyperlight guest has no `/proc/cpuinfo`. The pinned 1.32.0 CPU wheel tolerates this and can run the model in the guest. Recheck model loading and inference with the smoke requests when changing this pin.
   - onnxruntime's `.so` files need `libstdc++.so.6`, `libgcc_s.so.1`, `libpthread`, `libdl` and `librt` (copied in), and may need others.
   - If the import fails, run `ldd` on `onnxruntime/capi/onnxruntime_pybind11_state*.so` in the dependencies stage and copy whatever is missing.
2. **The prune step** in `Dockerfile.rootfs` removes `sympy`, `mpmath` and some onnxruntime tool subpackages. If an `ImportError` names any of them, delete that line.
3. **Pinned versions** in `requirements.txt` must have cp312 manylinux x86_64 wheels (`--only-binary=:all:` will fail loudly if they don't).
4. **Memory sizing and first-request latency** have not been measured.
5. **Ingress URL and port** are taken from the k3d guide. The actual port is printed by `ly deploy`.
6. **`ly build` and Docker build args.** It is unclear whether `ly build` forwards build args, which is why the model is swapped by editing the defaults.

## Future work

- **Handler mode with warmup.** Write a runtime adapter whose `snapshotWarmup` imports onnxruntime and loads the model, so the snapshot already contains a ready session. This would make clones warm and remove the need for `reuse`.
- **Kev backend.** Serve `jaredpalmer/Kev-*` GGUF through llama.cpp. Kev reads only the prefill and scores options with a pointer head, so there is no token generation. This brings real System One semantics (trained decisions, calibrated temperature, KV-cached state) once a guest-compatible build exists.
- **Calibration.** Fit a temperature per deployment on labelled decisions and set `DECIDER_TEMPERATURE`.
- **Batching across options.** Already batched within a request. Caching the premise is impossible with a cross-encoder, so a bi-encoder or a decoder with KV reuse is the next step if option counts are large.
