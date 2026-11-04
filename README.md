<!--
SPDX-FileCopyrightText: 2026 Thomas Steiner
SPDX-License-Identifier: Apache-2.0
-->

# WebNN graph key

A prototype of a content-derived cache key for WebNN graphs, written for
[webmachinelearning/webnn#971](https://github.com/webmachinelearning/webnn/issues/971):
"Investigate how to integrate WebNN caching with Cross-Origin Storage so that
compiled models can be used cross-origin."

A compiled `MLGraph` cannot itself be a Cross-Origin Storage (COS) entry. Its
bytes depend on the device, OS, backend, and driver, so no site knows its hash
in advance. What COS can hold is the source: the weights and the graph that uses
them. A compiled graph shared across origins then needs a key that the user
agent derives from that source, and that every site building the same model
arrives at. This repository shows that such a key can be computed from the
builder's graph alone, and that it is stable in real apps whose builder calls
happen in a different order on every load.

**[Try the demo](https://tomayac.github.io/webnn-graph-key/)** in a browser with
WebNN enabled (in Chromium,
`chrome://flags/#web-machine-learning-neural-network`).

## Method

[`graph-key.js`](graph-key.js) wraps `MLGraphBuilder.prototype` so that every
`MLOperand` carries a node of a Merkle DAG:

- A constant hashes to its descriptor and the SHA-256 of its bytes.
- An input hashes to its name and its descriptor.
- An op hashes to its name, its canonicalized arguments (object keys sorted,
  `label` dropped), and the hashes of its operand arguments. Each output of a
  multi-output op also hashes its index.
- `build()` hashes the named outputs, sorted by name.

The key depends only on the graph reachable from the outputs. A constant created
from an `MLTensor` has no bytes the page can hash, so a graph containing one
gets no key.

```js
import { installGraphKey, getGraphKey } from './graph-key.js';

installGraphKey();
// Build as usual.
const graph = await builder.build({ output });
console.log(getGraphKey(graph)); // Hex SHA-256.
```

In a user agent, the same computation would run in the WebNN implementation, and
the compiled artifact would be looked up by
`(graph key, context configuration, implementation fingerprint)`. The user agent
supplies the fingerprint (backend and version, OS, driver, and hardware) and
never exposes it to the page.

## Results

Measured with [`bench/samples.mjs`](bench/samples.mjs) against the live
[WebNN samples](https://webmachinelearning.github.io/webnn-samples-intro/) in
Chromium 159 (WebNN and Cross-Origin Storage flags on), Apple M4 Pro, macOS
27.2, three loads per model and device type. Load times are with weights in the
HTTP cache.

| Model                 | Weight files |  Weights |          `build()` CPU / GPU / NPU | Builder orders in 3 loads | Key (first 16 hex digits) |
| --------------------- | -----------: | -------: | ---------------------------------: | ------------------------: | ------------------------- |
| MobileNetV2           |          106 |  14.0 MB |     162–178 / 340–369 / 327–370 ms |                         3 | `24d8bd65b5f65225`        |
| ResNet50V2            |          259 | 102.4 MB |     456–534 / 769–861 / 751–817 ms |                         3 | `844e8425f7dcfba4`        |
| EfficientNet (fp16)   |          184 |  25.9 MB | 264–290 / 1251–1355 / 1220–1312 ms |                         3 | `1f0bb1dbb5f01a84`        |
| DeepLabV3 MobileNetV2 |          110 |   8.4 MB |     160–186 / 329–352 / 306–318 ms |                         3 | `8ae59657048daff2`        |
| Tiny YOLOv2           |           18 |  63.4 MB |     180–192 / 289–347 / 286–327 ms |                         1 | `bcb4e5d8423be96c`        |
| FaceNet               |          266 |  93.9 MB |    394–474 / 907–1008 / 897–939 ms |                         3 | `0197e59a5ce994a4`        |

- **The key is stable.** Every model got the same key on every load and on all
  three device types.
- **The builder call order is not.** Five of the six models called the builder
  in a different order on each of three loads. The samples start all their
  `constant()` fetches concurrently and continue as they resolve, so operand
  creation order follows network timing. A key based on the sequence of builder
  calls would change from load to load, even on one origin.
- **No graph caching happens today.** Repeat `build()` calls take as long as the
  first on every device type. Chromium has no `saveGraph()` or `loadGraph()`.
- **Per-tensor weight files are a poor fit for cross-site COS.** These models
  fetch 18 to 266 files each. COS caps how many lookups an origin can make
  cross-site, so a model split this finely is mostly unshareable across sites.
  Bundling each model's constants into one file avoids that.

## Precedents

- **Wasm code caching in V8**
  ([blog post](https://v8.dev/blog/wasm-code-caching)) stores the optimized
  machine code in a code cache that is physically separate from the resource
  cache, keyed by the `.wasm` URL and double-keyed per site. It is written once
  the optimizing compiler finishes, and it is invalidated when the resource
  changes or V8 updates. Compiled modules are often five to seven times larger
  than the `.wasm` file. The post notes that "every web site must perform at
  least one full compilation of a WebAssembly module." A key derived from
  content removes that per-site cost.
- **LiteRT-LM**
  ([file format](https://developers.google.com/edge/litert-lm/file_builder))
  packs one LLM as a `.litertlm` container with separate `prefill`, `decode`,
  and `embedder` TFLite sections, a tokenizer, and metadata. The builder adds a
  `uuid` and a `creation_timestamp` that the runtime uses "to identify the model
  build uniquely and manage compiled cache invalidation." That is a build
  identity: two byte-identical models built separately get different keys, and
  one model yields several graphs.

## Run the benchmark

Start a Chromium-based browser with a debugging port and a profile of its own,
enable `chrome://flags/#web-machine-learning-neural-network` in that profile,
and restart it. Then run the benchmark (Node.js 22 or later):

```sh
open -na "Google Chrome Canary" --args --remote-debugging-port=9222 \
  --user-data-dir="$HOME/.cache/webnn-graph-key-profile"
node bench/samples.mjs --port 9222 --runs 3 --devices cpu,gpu,npu
```

## Limitations

- The shim hashes op arguments as passed. Equivalent spellings, such as an
  explicit default versus an omitted option, produce different keys. A user
  agent would normalize arguments first, since it already validates them.
- Hashing `ArrayBuffer` constants touches every byte once. Constants backed by
  COS handles would let the user agent use the stored hash without reading the
  bytes.

## License

Apache 2.0. See [LICENSE](LICENSE).
