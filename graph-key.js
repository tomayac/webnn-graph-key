// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

/**
 * Content-derived cache keys for WebNN graphs.
 *
 * `installGraphKey()` wraps `MLGraphBuilder.prototype` so that every
 * `MLOperand` carries a node of a Merkle DAG:
 *
 * - A constant hashes to its descriptor and the SHA-256 of its bytes.
 * - An input hashes to its name and its descriptor.
 * - An op hashes to its name, its canonicalized arguments (object keys sorted,
 *   `label` dropped), and the hashes of its operand arguments. Each output of a
 *   multi-output op additionally hashes its index.
 * - `build()` hashes the named outputs, sorted by name.
 *
 * The key therefore depends only on the graph reachable from the outputs. The
 * order in which builder methods were called does not affect it, and neither
 * does the device the graph is built for.
 *
 * Constants created from an `MLTensor` have no bytes the page can hash, so they
 * make the graph unkeyable: `getGraphKey()` then resolves to `null`.
 *
 * A constant backed by a byte range of a `Blob` hashes to its descriptor, the
 * SHA-256 of the whole `Blob`, and the range. This models the proposed
 * `constant(descriptor, blob, {offset, length})` overload, where a `File` read
 * from Cross-Origin Storage carries the hash of its entry, so a user agent
 * never reads the bytes to key the graph. `constantFromBlob()` emulates that
 * overload in browsers that lack it.
 */

const encoder = new TextEncoder();

const toHex = (buffer) =>
  Array.from(new Uint8Array(buffer), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');

// `crypto.subtle.digest()` copies its input synchronously, so later mutation of
// the caller's buffer cannot change the hash.
const sha256 = async (data) =>
  toHex(await crypto.subtle.digest('SHA-256', data));

const hashJSON = (value) => sha256(encoder.encode(JSON.stringify(value)));

const UNKEYABLE = Symbol('unkeyable');

const describe = (descriptor) => ({
  dataType: descriptor.dataType,
  shape: Array.from(descriptor.shape ?? descriptor.dimensions ?? []),
});

const bytesOf = (view) =>
  new Uint8Array(view.buffer, view.byteOffset, view.byteLength);

// `MLOperand` -> Promise<hex digest | UNKEYABLE>.
const nodes = new WeakMap();

// `Blob` -> Promise<hex digest>, so that many constants backed by one weights
// file hash it once. A user agent would use the stored COS hash instead.
const blobHashes = new WeakMap();
const hashBlob = (blob) => {
  if (!blobHashes.has(blob)) {
    blobHashes.set(
      blob,
      blob.arrayBuffer().then((buffer) => sha256(buffer)),
    );
  }
  return blobHashes.get(blob);
};

const rangeOf = (blob, { offset = 0, length = blob.size - offset } = {}) => ({
  offset,
  length,
});

const blobNode = (descriptor, blob, range) =>
  hashBlob(blob).then((hash) =>
    hashJSON(['constant', describe(descriptor), { blob: hash, ...range }]),
  );

const isBlob = (value) => typeof Blob !== 'undefined' && value instanceof Blob;

/**
 * Installs the wrappers. Returns `uninstall()`, which restores the original
 * methods. Graphs built while installed can be looked up with `getGraphKey()`.
 */
export function installGraphKey() {
  const proto = MLGraphBuilder.prototype;
  if (proto.__graphKeyInstalled) {
    return proto.__graphKeyInstalled;
  }
  const originals = new Map();
  const nodeOf = (operand) => {
    const node = nodes.get(operand);
    // An operand built before installation, or by an unwrapped method.
    return node ?? Promise.resolve(UNKEYABLE);
  };

  // Canonicalizes one argument. Operands become `{$: hash}`, typed arrays
  // become `{bytes: hash}`, plain objects get sorted keys, and BigInts become
  // tagged strings so `JSON.stringify()` can encode them.
  const canonicalize = async (value) => {
    if (value instanceof MLOperand) {
      const hash = await nodeOf(value);
      if (hash === UNKEYABLE) throw UNKEYABLE;
      return { $: hash };
    }
    if (typeof MLTensor !== 'undefined' && value instanceof MLTensor) {
      throw UNKEYABLE;
    }
    if (Array.isArray(value)) return Promise.all(value.map(canonicalize));
    if (ArrayBuffer.isView(value))
      return { bytes: await sha256(bytesOf(value)) };
    if (value instanceof ArrayBuffer) return { bytes: await sha256(value) };
    if (typeof value === 'bigint') return { bigint: String(value) };
    if (value && typeof value === 'object') {
      const out = {};
      for (const key of Object.keys(value).sort()) {
        if (key === 'label') continue;
        out[key] = await canonicalize(value[key]);
      }
      return out;
    }
    return value ?? null;
  };

  const settle = (promise) =>
    promise.catch((error) => {
      if (error === UNKEYABLE) return UNKEYABLE;
      throw error;
    });

  const wrap = (name, makeNode) => {
    const original = proto[name];
    originals.set(name, original);
    proto[name] = function (...args) {
      const result = original.apply(this, args);
      makeNode(result, args);
      return result;
    };
  };

  wrap('constant', (operand, args) => {
    let node;
    if (typeof args[0] === 'string') {
      // `constant(type, value)`: a scalar.
      node = canonicalize(args[1]).then((value) =>
        hashJSON(['scalar', args[0], value]),
      );
    } else if (typeof MLTensor !== 'undefined' && args[0] instanceof MLTensor) {
      node = Promise.resolve(UNKEYABLE);
    } else if (isBlob(args[1])) {
      // The proposed overload, in a browser that has it.
      node = blobNode(args[0], args[1], rangeOf(args[1], args[2]));
    } else {
      const [descriptor, data] = args;
      const bytes = ArrayBuffer.isView(data) ? bytesOf(data) : data;
      node = sha256(bytes).then((hash) =>
        hashJSON(['constant', describe(descriptor), hash]),
      );
    }
    nodes.set(operand, node);
  });

  wrap('input', (operand, [name, descriptor]) => {
    nodes.set(operand, hashJSON(['input', name, describe(descriptor)]));
  });

  const skip = new Set(['constructor', 'build', 'constant', 'input']);
  for (const name of Object.getOwnPropertyNames(proto)) {
    if (skip.has(name)) continue;
    const descriptor = Object.getOwnPropertyDescriptor(proto, name);
    if (typeof descriptor.value !== 'function') continue;
    wrap(name, (result, args) => {
      const node = settle(
        canonicalize(args).then((canonical) => hashJSON([name, canonical])),
      );
      const outputs = Array.isArray(result) ? result : [result];
      outputs.forEach((output, index) => {
        if (!(output instanceof MLOperand)) return;
        nodes.set(
          output,
          outputs.length === 1
            ? node
            : node.then((hash) =>
                hash === UNKEYABLE ? hash : hashJSON([hash, index]),
              ),
        );
      });
    });
  }

  const originalBuild = proto.build;
  originals.set('build', originalBuild);
  proto.build = async function (outputs) {
    const keyPromise = settle(
      (async () => {
        const named = {};
        for (const name of Object.keys(outputs).sort()) {
          const hash = await nodeOf(outputs[name]);
          if (hash === UNKEYABLE) throw UNKEYABLE;
          named[name] = hash;
        }
        return hashJSON(['graph', named]);
      })(),
    );
    const graph = await originalBuild.call(this, outputs);
    const key = await keyPromise;
    graphKeys.set(graph, key === UNKEYABLE ? null : key);
    return graph;
  };

  const uninstall = () => {
    for (const [name, original] of originals) proto[name] = original;
    delete proto.__graphKeyInstalled;
  };
  Object.defineProperty(proto, '__graphKeyInstalled', {
    value: uninstall,
    configurable: true,
  });
  return uninstall;
}

const graphKeys = new WeakMap();

/**
 * Returns the hex SHA-256 key of a graph built while `installGraphKey()` was
 * active, `null` if the graph contains a constant without hashable bytes, and
 * `undefined` if the graph was built without the wrappers.
 */
export function getGraphKey(graph) {
  return graphKeys.get(graph);
}

/**
 * Emulates the proposed `builder.constant(descriptor, blob, {offset, length})`
 * overload: reads the byte range of `blob`, creates the constant from it, and
 * keys the constant by the hash of the whole `blob` plus the range, as a user
 * agent would key a `File` read from Cross-Origin Storage. `length` defaults
 * to the rest of the `Blob`.
 */
export async function constantFromBlob(builder, descriptor, blob, options) {
  const range = rangeOf(blob, options);
  const bytes = await blob
    .slice(range.offset, range.offset + range.length)
    .arrayBuffer();
  const operand = builder.constant(descriptor, bytes);
  if (MLGraphBuilder.prototype.__graphKeyInstalled) {
    nodes.set(operand, blobNode(descriptor, blob, range));
  }
  return operand;
}
