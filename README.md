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

**[Check the `constant()` overload that takes a `Blob`](https://tomayac.github.io/webnn-graph-key/blob-constant/)**
in the
[experimental Chromium build](https://github.com/tomayac/Chromium/releases/tag/chromium-cos-macos-arm64-2026-12-10)
that implements it, started with
`--enable-features=CrossOriginStorage,WebMachineLearningNeuralNetwork`.

## Background

An AI model has two parts. The _recipe_ is a fixed sequence of math steps
("multiply the input by these numbers, add those, keep only the positive
results, repeat"). The _ingredients_ are the weights: millions of numbers
learned during training, and by far the larger part (8 to 102 MB for the sample
models below).

With WebNN, a page dictates the recipe to the browser one step at a time through
`MLGraphBuilder`. Each step is a node, and the arrows between steps say which
result feeds which step. That flowchart is the _graph_. When the page calls
`build()`, the browser translates the graph into the native format of the chip
that will run it (CPU, GPU, or NPU, for example through Core ML on macOS), much
like a compiler turns source code into a program for one processor.

Every visit pays twice: once to download the weights (seconds on a first visit,
cached per site afterwards), and once to translate the graph (0.2 to 1.4 seconds
for the sample models, and
[16 to 85 seconds](https://github.com/webmachinelearning/webnn/issues/807) for
larger models on Apple devices). Nothing caches the translation today. COS can
already share the download across sites. The goal of #971 is to share the
translation too, so that ten sites using one model cost one download and one
translation per chip.

Reuse needs a name for the translated graph. A hash of the translated bytes
cannot serve, since those bytes differ per machine and no site knows them in
advance. A name the site picks cannot serve either, because one site could leave
an entry under an agreed name for another site to find, which is a tracking
channel. The name has to be computed by the browser from the recipe and the
ingredients, so that every site using the same model arrives at it and none can
choose it. The complication this prototype addresses is that real apps dictate
the recipe in whatever order their weight downloads finish, so the same model
arrives as a different sequence of calls on every visit.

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
import { installGraphKey, getGraphKey } from "./graph-key.js";

installGraphKey();
// Build as usual.
const graph = await builder.build({ output });
console.log(getGraphKey(graph)); // Hex SHA-256.
```

`constantFromBlob(builder, descriptor, blob, { offset, length })` emulates the
[proposed](#proposed-integration) `constant()` overload that takes a `Blob`. It
reads the byte range and keys the constant by the hash of the whole `Blob` plus
the range, so constants sliced from one weights file get the same key in any
builder order. In a browser that has the overload, `installGraphKey()` keys
constants created through it the same way.

## Proposed integration

In a browser, the same computation would run inside the WebNN implementation.
This section sketches the split between page and browser. The COS calls exist
today. The `constant()` overload that takes a `Blob` exists in an
[experimental Chromium build](https://github.com/tomayac/Chromium/releases/tag/chromium-cos-macos-arm64-2026-12-10),
where the range is required. The browser-side caching behavior is hypothetical.

### Developer code

The page describes the graph exactly as it does today and passes weights by
reference:

```js
// Weights ship as one file with a published SHA-256 and live in COS.
let handle;
try {
  handle = await navigator.crossOriginStorage.getFileHandle(weightsHash);
} catch {
  // Not stored yet: download once and write it into COS.
  handle = await navigator.crossOriginStorage.getFileHandle(weightsHash, {
    create: true,
    origins: "*",
  });
  const writable = await handle.createWritable();
  await (await fetch("weights.bin")).body.pipeTo(writable);
}

// Hypothetical: a constant backed by a byte range of a Blob, here a File read
// from COS. The bytes are read when build() runs.
const file = await handle.getFile();
const w = builder.constant(
  { dataType: "float32", shape: [32, 3, 3, 3] },
  file,
  { offset: 0, length: 3456 },
);
// ...the remaining steps, unchanged...
const graph = await builder.build({ output }); // Unchanged.
```

The overload accepts any `Blob`. A `File` read from COS carries the hash of its
COS entry. The page chooses no key, calls no `saveGraph()`, and has no cache-hit
branch. It cannot tell whether a hit happened. In practice, frameworks such as
ONNX Runtime Web, LiteRT.js, or Transformers.js would contain this code, so most
app developers would write nothing new. The overload is close to the URL-backed
initializers discussed at the
[October 2026 F2F](https://www.w3.org/2026/10/26-webmachinelearning-minutes.html).

### Browser

1. While the graph is described, the browser computes each node's hash. A
   constant from a `File` read from COS hashes to the stored SHA-256 plus its
   byte range, so no weight bytes are read.
2. On `build()`, it combines the node hashes into the graph key, the computation
   in `graph-key.js`.
3. It adds a private part: chip, backend and its version, OS, and driver. Pages
   never see this part.
4. It checks the gate. A cross-site hit requires that the page may read every
   referenced COS entry under the COS rules (origin lists, the Public Hash List,
   and occasional simulated misses). Each hit also costs one lookup from the
   cross-site lookup budget, because the graph structure and options are
   page-chosen
   ([COS derived artifacts](https://wicg.github.io/cross-origin-storage/#derived-artifacts)).
   Once the budget is spent, the browser compiles anew, as if no compiled graph
   existed.
5. On a hit, it loads the compiled graph and never reads the weights. The page
   saves both the download and the compile.
6. On a miss, it reads the weights from COS, compiles, and stores the result
   next to the COS entries, sealed with a browser-held key so a compromised
   process cannot plant a forged one.
7. It discards compiled graphs when the browser, OS, or driver updates, the way
   V8 drops cached Wasm code on each release.

Pages that pass plain `ArrayBuffer`s or other `Blob`s still get a key, computed
by hashing the bytes, but only for a cache within one site, as in the
[MLGraph cache explainer](https://github.com/webmachinelearning/webnn/blob/main/cache-explainer.md).

### On disk

The original weights stay in COS next to the compiled graphs:

- Recompiling needs them after every browser, OS, or driver update, and the
  first time the model runs on another chip.
- One weights file can feed several graphs: different input shapes, the separate
  prefill and decode graphs of an LLM, or the partitions a framework creates
  when some steps fall back to the CPU.
- COS promises that `getFileHandle(hash)` returns the bytes.

The browser keeps no table from COS hash to graph key. The graph key is
recomputed from the page's description on every visit, which takes milliseconds,
and the same weights under a different recipe give a different graph anyway. The
index maps graph key plus the private part to a compiled result, and each result
lists the COS entries it was built from:

```
COS store (exists today)
  sha256:ab12… → weights.bin (102 MB)

Compiled graph cache (new)
  (graph 844e84…, Core ML 8.x, NPU, macOS 27.2) → compiled package
  (graph 844e84…, Core ML 8.x, GPU, macOS 27.2) → compiled package
  depends on: [sha256:ab12…]
```

The dependency list drives three things: gating (a page gets a compiled result
only if it may read every listed entry), eviction (compiled results go when
their sources go), and storage accounting (charged to COS and to no single
site). The relation is many-to-many, so the list lives with each compiled entry.

A compiled graph may embed its own copy of the weights, often repacked for the
chip, which is typical for Core ML. The model then occupies disk once as source
and once per chip it was compiled for. Backends that can read weights from an
external file could reference the COS bytes and store only the compiled
instructions. A browser could also evict the source under storage pressure and
keep only compiled graphs, at the cost of a download on the next miss.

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
  `File`s read from COS would let the user agent use the stored hash without
  reading the bytes.

## License

Apache 2.0. See [LICENSE](LICENSE).
