I took a first pass at this with the [WebNN samples](https://webmachinelearning.github.io/webnn-samples-intro/) as real apps. Prototype, demo, and numbers: [tomayac/webnn-graph-key](https://github.com/tomayac/webnn-graph-key).

**The compiled graph can't be the COS entry.** Its bytes differ per device, OS, backend, and driver, so no site knows its hash in advance. COS holds the weights, and the compiled graph is a derived artifact the user agent stores next to them. Its key has to be computed by the user agent from the graph, because a page-chosen key as in `saveGraph(key, graph)` would be a cross-origin communication channel.

**Hashing the graph structure gives a stable key.** The samples fire all `constant()` fetches concurrently, so five of six models called the builder in a different order on every load. A Merkle hash over the builder's DAG (op, options, input hashes, and the SHA-256 of each constant) gave every model the same key on every load and on CPU, GPU, and NPU. The user agent then looks up `(graph key, private implementation fingerprint)`.

**COS-backed constants make an implicit cache cheap.** If `constant()` could take a COS handle (close to the URL-backed initializers from the F2F), the user agent would know each constant's hash without reading the weights. A hit would then skip both the download and the compile, which answers the main argument against implicit caching in #807. Pages would choose no keys.

**Per-tensor weight files don't fit cross-site COS.** The samples fetch 18 to 266 files per model, far above COS's cross-site lookup budget. Weights need to ship as one or a few files.

**Precedents.** V8's [Wasm code cache](https://v8.dev/blog/wasm-code-caching) is keyed by URL and per site, so "every web site must perform at least one full compilation." A content-derived key removes that cost. [LiteRT-LM](https://developers.google.com/edge/litert-lm/file_builder) invalidates its compiled cache by a build-time UUID, so byte-identical models never share a compile.

**Open questions:**
- `build()` timing reveals that some origin ran this graph on this device. Possible mitigations are restricting cross-site hits to graphs whose constants are on the Public Hash List, plus GREASE'ing.
- Compiled artifacts come from the ML service process, so the user agent should bind each one to its key.
- Compiled graphs should count toward COS quota, and embedded weights mean one extra copy per device (@mtavenrath's point in #807).
