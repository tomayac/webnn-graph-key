// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

// Loads models from the live WebNN samples in a Chromium-based browser that
// exposes the DevTools protocol, and reports for each model and device type:
// weight file count and bytes, `load()` and `build()` times, whether the
// builder call order was the same on every load, and the graph key from
// `graph-key.js`.
//
// Usage: node bench/samples.mjs [--port 9222] [--runs 3] [--devices cpu,gpu,npu]
// Start the browser with `--remote-debugging-port` and WebNN enabled first.

import { readFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';

const { values: flags } = parseArgs({
  options: {
    port: { type: 'string', default: '9222' },
    runs: { type: 'string', default: '3' },
    devices: { type: 'string', default: 'cpu,gpu,npu' },
  },
});

const SAMPLES = 'https://webmachinelearning.github.io/webnn-samples';
const MODELS = [
  ['image_classification', 'mobilenet_nchw.js', 'MobileNetV2Nchw'],
  ['image_classification', 'resnet50v2_nchw.js', 'ResNet50V2Nchw'],
  ['image_classification', 'efficientnet_fp16_nchw.js', 'EfficientNetFP16Nchw'],
  ['semantic_segmentation', 'deeplabv3_mnv2_nchw.js', 'DeepLabV3MNV2Nchw'],
  ['object_detection', 'tiny_yolov2_nchw.js', 'TinyYoloV2Nchw'],
  ['face_recognition', 'facenet_nchw.js', 'FaceNetNchw'],
];

const graphKeySource = await readFile(
  new URL('../graph-key.js', import.meta.url),
  'utf8',
);

// Runs in the sample page. Imports `graph-key.js` from a `blob:` URL, wraps
// the builder a second time to record call order, then loads and builds the
// model `runs` times.
const inPage = async (source, modulePath, className, deviceType, runs) => {
  const url = URL.createObjectURL(
    new Blob([source], { type: 'text/javascript' }),
  );
  const { installGraphKey, getGraphKey } = await import(url);
  installGraphKey();
  const proto = MLGraphBuilder.prototype;
  let trace = null;
  for (const name of Object.getOwnPropertyNames(proto)) {
    const d = Object.getOwnPropertyDescriptor(proto, name);
    if (name === 'constructor' || typeof d.value !== 'function') continue;
    const original = d.value;
    proto[name] = function (...args) {
      if (trace && name !== 'build') {
        trace.push(
          name === 'constant' && args[0]?.shape
            ? `constant[${args[0].shape}]`
            : name,
        );
      }
      return original.apply(this, args);
    };
  }
  const { [className]: Model } = await import(modulePath);
  // The default Resource Timing buffer holds 250 entries, fewer than some
  // models have weight files.
  performance.setResourceTimingBufferSize(100000);
  const results = [];
  for (let run = 0; run < runs; run++) {
    performance.clearResourceTimings();
    trace = [];
    const net = new Model();
    const t0 = performance.now();
    const output = await net.load({ deviceType });
    const t1 = performance.now();
    const order = trace.join('|');
    trace = null;
    // The samples keep the built graph in `graph_`.
    await net.build(output);
    const t2 = performance.now();
    const files = [
      ...new Set(
        performance
          .getEntriesByType('resource')
          .map((e) => e.name)
          .filter((n) => n.endsWith('.npy')),
      ),
    ];
    let bytes = 0;
    if (run === 0) {
      // The CDN sends no `Timing-Allow-Origin`, so size the files from the
      // page's own HTTP cache.
      for (const f of files) {
        bytes += (await (await fetch(f)).arrayBuffer()).byteLength;
      }
    }
    results.push({
      loadMs: Math.round(t1 - t0),
      buildMs: Math.round(t2 - t1),
      files: files.length,
      bytes,
      order,
      key: getGraphKey(net.graph_) ?? null,
    });
    net.context_?.destroy?.();
  }
  return results;
};

async function debuggerBase(port) {
  for (const host of [`http://127.0.0.1:${port}`, `http://[::1]:${port}`]) {
    try {
      await fetch(`${host}/json/version`);
      return host;
    } catch {}
  }
  throw new Error(`No DevTools endpoint on port ${port}.`);
}

async function evaluateInPage(base, pageUrl, expression) {
  const target = await (
    await fetch(`${base}/json/new?about:blank`, { method: 'PUT' })
  ).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r, { once: true }));
  let id = 0;
  const pending = new Map();
  const events = [];
  ws.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data);
    if (pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    } else if (message.method) {
      for (const listener of events) listener(message);
    }
  });
  const send = (method, params = {}) =>
    new Promise((resolve) => {
      pending.set(++id, resolve);
      ws.send(JSON.stringify({ id, method, params }));
    });
  events.push((m) => {
    if (m.method === 'Runtime.exceptionThrown') {
      console.error(m.params.exceptionDetails.exception?.description);
    }
  });
  await send('Runtime.enable');
  await send('Page.enable');
  const loaded = new Promise((resolve) =>
    events.push((m) => m.method === 'Page.loadEventFired' && resolve()),
  );
  await send('Page.navigate', { url: pageUrl });
  await loaded;
  const response = await send('Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  ws.close();
  await fetch(`${base}/json/close/${target.id}`);
  if (response.result.exceptionDetails) {
    throw new Error(
      response.result.exceptionDetails.exception?.description ??
        response.result.exceptionDetails.text,
    );
  }
  return response.result.result.value;
}

const base = await debuggerBase(flags.port);
const rows = [];
for (const deviceType of flags.devices.split(',')) {
  for (const [dir, file, className] of MODELS) {
    const expression = `(${inPage})(${JSON.stringify(graphKeySource)}, './${file}', '${className}', '${deviceType}', ${Number(flags.runs)})`;
    try {
      const runs = await evaluateInPage(base, `${SAMPLES}/${dir}/`, expression);
      const orders = new Set(runs.map((r) => r.order)).size;
      const keys = new Set(runs.map((r) => r.key));
      rows.push({
        model: className,
        device: deviceType,
        files: runs[0].files,
        MB: +(runs[0].bytes / 1e6).toFixed(1),
        loadMs: runs.map((r) => r.loadMs).join(' / '),
        buildMs: runs.map((r) => r.buildMs).join(' / '),
        builderOrders: `${orders} of ${runs.length}`,
        key: keys.size === 1 ? runs[0].key?.slice(0, 16) : 'UNSTABLE',
      });
    } catch (error) {
      rows.push({ model: className, device: deviceType, error: error.message });
    }
    console.error(`done: ${className} on ${deviceType}`);
  }
}
console.table(rows);
