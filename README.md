# lampyr-decider

A CPU-only **decider model** served as a [Lampyr](https://github.com/hyperlight-dev/lampyr) Service on a local **k3d** cluster. Each request runs inside a Hyperlight micro-VM. No GPU is needed.

The service has the same API shape as TypeSafe's System One (`POST /v1/systemone`), the API used by Jev and by Kev, Jared Palmer's open-weight replica. Callers send a state and a set of questions. Each question is one of:

- `noul`: a yes/no probability
- `choice`: pick one of N options
- `score`: a point on an ordered scale

Each answer comes back as a calibrated-looking probability distribution over the options the caller supplied. In other words, it is a classifier whose label set is given at request time.

The backend is not a System One model. It is a **6-layer, int8-quantised NLI cross-encoder** (`MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33`, 13 MB ONNX, MIT). Every option becomes an entailment hypothesis, as in zero-shot classification. Read [Limitations](#limitations) before relying on its numbers.

> **Status:** Standalone Python inference and end-to-end inference through the Lampyr v0.1.1 k3d deployment have been verified. See [docs/design.md](docs/design.md#unverified-assumptions) for remaining assumptions.

## Architecture

```mermaid
flowchart LR
  client[curl / app] -->|HTTPS :PORT| ingress[k3d ingress]
  ingress --> router[Lampyr router]
  router --> fiberd[Fiberd on node]
  subgraph vm[Hyperlight micro-VM - fiber]
    uvicorn[server.py uvicorn] --> app[application.py FastAPI]
    app --> api[decider.api System One logic]
    api --> onnx[decider.model ONNX Runtime CPU int8]
    onnx --> weights[(/models/decider baked into rootfs)]
  end
  fiberd -->|clone snapshot, reuse for 60s idle| vm
```

- **Standalone Python app.** `server.py` starts Uvicorn and `application.py` holds the FastAPI app. The model, tokenizer, onnxruntime, numpy and some extra native libraries go into the rootfs (`Dockerfile.rootfs`).
- **Model baked into the image.** The model is fetched at a pinned revision and checked by sha256 at build time. Nothing is downloaded at runtime, and fibers have no outbound network.
- **Lazy load + reuse mode.** The model loads on the first `/v1/systemone` request, not at boot. This keeps the snapshot clone fast enough for Fiberd's readiness deadline. `execution.mode: reuse` keeps a warm fiber, with its model loaded, for 60 s of idle time.

## Layout

```
lampyr.workspace.yaml        Workspace: exposes the decider service through ingress
k3d.yaml                     ly cluster install provider config (registry/ingress ports)
services/decider/
  lampyr.yaml                Project: standalone python app, 1Gi / 500m, reuse execution
  Dockerfile.rootfs          deps + native libs + pinned model -> hluk-python-rootfs
  Dockerfile                 final scratch image (kernel + snapshot), as in Lampyr's examples
  server.py, application.py  Uvicorn entrypoint and FastAPI routes
  decider/api.py             System One request validation, hypotheses, probabilities, confidence
  decider/model.py           ONNX Runtime NLI scorer (single-threaded, CPU)
  decider/render.py          JSON state -> labelled text
  tools/fetch_model.py       pinned Hugging Face download with sha256 check
  tests/test_api.py          unit tests with a fake scorer
examples/*.json              sample requests
scripts/                     init-repo, cluster-up, deploy, smoke, cluster-down
```

## Prerequisites

Lampyr needs **Linux/amd64** with a writable `/dev/kvm`, Docker with Buildx, `kubectl` and `gh` (authenticated). k3d does not need to be installed separately, because Lampyr's provider runs it from a tools container.

Install the Lampyr CLI:

```bash
gh release download v0.1.1 --repo hyperlight-dev/lampyr --pattern install-ly.sh
bash install-ly.sh v0.1.1
export PATH="$HOME/.local/bin:$PATH"
ly doctor
```

The rootfs build uses PyPI by default. If your network requires a different public HTTPS package index, create a local `services/decider/pip-build.conf` with `[global]` and `index-url = https://your-mirror.example/simple` on separate lines. The file is Git-ignored and used only during the dependency build. Do not put credentials in the Docker build context.

## Quick start

```bash
bash scripts/cluster-up.sh       # k3d cluster "lampyr-decider" + Lampyr platform
bash scripts/deploy.sh           # ly build + ly deploy; prints https://decider.default.localhost:PORT/
bash scripts/smoke.sh https://decider.default.localhost:PORT
bash scripts/cluster-down.sh     # when finished
```

If you have `just`, the same steps are `just cluster-up deploy`, then `just smoke URL`. Set `LAMPYR_CLUSTER` to use a different cluster name (at most 32 characters).

To build without deploying, run `ly build services/decider`.

If v0.1.1 reports a missing `k8s/hyperlight-device-plugin.yaml` during cluster startup, link the already installed platform manifests into the workspace and retry:

```bash
ln -sT "${LAMPYR_HOME:-$HOME/.lampyr}/platforms/0.1.1/k8s" k8s
just cluster-up
```

Lampyr rejects inline Docker credentials. Use a Docker credential helper, or, for public images on the default local Docker daemon, run cluster startup with a temporary empty config:

```bash
(
  docker_config=$(mktemp -d)
  trap 'rmdir -- "$docker_config"' EXIT
  DOCKER_CONFIG="$docker_config" just cluster-up
)
```

There are two other ways to run it:

- `ly dev .` runs the same rootfs in local micro-VMs without Kubernetes, at `http://decider.default.localhost:8080/`.
- `just run-local` runs it as a plain Python process on `:8080`. It requires Python 3.12 with `venv` support, downloads the pinned model, and installs the serving dependencies in `.venv/` without changing the system Python. Use `just smoke http://localhost:8080` from another terminal to test it.

The first `/v1/systemone` call on a new fiber loads the model. Expect it to be noticeably slower than the calls that follow.

## Example: route a support ticket

With `just run-local` running, use the [Python client](examples/route_ticket.py) from a second terminal. It needs no extra packages:

```bash
python3 examples/route_ticket.py
python3 examples/route_ticket.py "My package was marked delivered, but I never received it."
```

The client sends a `choice` question for the support team and a `noul` question for same-day urgency in one `POST /v1/systemone` request. It prints a suggested team, a confidence score, and an urgency score. These are model outputs, not calibrated probabilities or automatic routing rules.

Use `--url` or `DECIDER_URL` to point at another decider instance. If it requires a bearer token, set `DECIDER_API_KEY` in the client's environment.

## Load test

With `hey` installed, set `URL` to the URL printed by `just deploy` and run `just load "$URL"`. It warms the endpoint, then sends 504 measured requests at concurrency 8. When overriding `N` or `C`, choose an `N` divisible by `C`: `hey` otherwise drops the remainder. The recipe exits nonzero for warm-up failures, non-200 responses, or transport errors.

On Lampyr v0.1.1, the default 2 GiB Fiberd pod can shed clones under this workload, returning `503 no Fiber is available for this Revision`. If the node has enough memory, resize the active revision before the benchmark:

```bash
ly scale --context k3d-lampyr-decider --max-fibers 256 services/decider
just load "$URL"
```

In v0.1.1 this also raises the pod's memory request and limit to 4.5 GiB. It applies to the active revision; reapply it after deploying a new revision if needed. Use your cluster's context if you set `LAMPYR_CLUSTER`.

## API

`POST /v1/systemone`

```bash
curl -k https://decider.default.localhost:PORT/v1/systemone \
  -H 'content-type: application/json' --data @examples/ticket-routing.json
```

```json
{
  "model": "MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33",
  "answers": {
    "team":   {"type": "choice", "choice": "billing", "confidence": 0.71,
               "probabilities": {"billing": 0.81, "shipping": 0.07, "returns": 0.12}},
    "urgent": {"type": "noul", "noul": 0.64}
  },
  "usage": {"input_tokens": 212, "output_tokens": 0},
  "latency_ms": 38
}
```

(The numbers above are illustrative, not measured.)

| Question | `criteria` | Answer |
|---|---|---|
| `noul` | optional `{"true": text, "false": text}` | `noul`: P(yes) |
| `choice` | `{key: description or null}`, 1 to 255 options | `choice`, `probabilities`, `confidence` = (p_max - 1/K)/(1 - 1/K) |
| `score` | ordered list of level descriptions (lowest first), 1 to 255 | `score` = expected level index, `legend`, `probabilities`, `confidence` |

- `state` can be a string or any JSON value. JSON is rendered as indented `key: value` text, up to 32 levels deep.
- Extension: each question can set `hypothesis_template`, for example `"This ticket is about {description}."`.
- Other endpoints: `GET /healthz` (does not load the model), `GET /v1/models`.
- Errors: `422` for invalid requests, `413` above `DECIDER_MAX_BODY_BYTES` (1 MiB), `401` when `DECIDER_API_KEY` is set and the bearer token does not match.

**How questions become NLI hypotheses**

- The state is the premise.
- A `choice` makes one hypothesis per option: `"{instructions} {key}: {description}."`. A softmax over the entailment logits gives the distribution.
- A `noul` question ending in `?` is turned into a pair, `The answer to "…" is yes/no.`, and compared through a softmax. A statement uses the model's own entailment probability.
- A `score` is a softmax over level hypotheses, and the expected index is reported.

## Configuration

The app reads these environment variables:

- `DECIDER_MODEL_DIR` (default `/models/decider`)
- `DECIDER_MAX_LENGTH` (default 512)
- `DECIDER_BATCH_SIZE` (default 16)
- `DECIDER_TEMPERATURE` (default 1.0, applied to choice and score logits)
- `DECIDER_API_KEY`
- `DECIDER_MAX_BODY_BYTES`

Lampyr v0.1.1's `lampyr.yaml` has **no `env` field**. Inside the cluster you therefore get the defaults. To change one, set it in `server.py` before the app is imported, or bake it into the rootfs.

## Changing the model

Any BERT-style NLI or zero-shot cross-encoder with an ONNX export, `tokenizer.json`, and `id2label` containing `entailment` should work. Edit the `ARG MODEL_*` defaults in `services/decider/Dockerfile.rootfs` and the `DEFAULTS` in `tools/fetch_model.py`. For example, for the stronger 3-class model:

```
MODEL_REPO=Xenova/nli-deberta-v3-xsmall
MODEL_REVISION=2a4f614a701367a02d51389039afc998faeda637
MODEL_FILE=onnx/model_int8.onnx
MODEL_SHA256=e1878da6c3a689d7e7beb9703395880016c3585cd127f875be0acad02405737b
```

That model is about 90 MB instead of 13 MB, which grows the initrd. Check `resources.memory` after switching.

## Limitations

- **Not Jev or Kev.**
  - The API shape matches, but the scores come from a small NLI model, not from a decision-trained LLM with a pointer head.
  - Probabilities are softmaxed NLI logits and **are not calibrated**.
  - Expect much lower accuracy on nuanced or multi-step decisions.
  - For a faithful open model, see Kev (GGUF/llama.cpp) in [docs/design.md](docs/design.md#future-work).
- **Cost grows with options.** It is a cross-encoder, so each option re-reads the state: K options cost K forward passes, and nothing from the state is cached.
- **512-token window.** Longer state is truncated from the premise side, and the response then includes `"truncated": true`.
- **First-request latency.** The model is loaded lazily on each new fiber.

## License

- The code is MIT (add a `LICENSE` file if you publish it).
- The default model is MIT. The alternative `Xenova/nli-deberta-v3-xsmall` follows its upstream license; check it before use.
