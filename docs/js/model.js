// The Transformer of src/model.py in plain JavaScript. It takes one token at a time and keeps the keys and values of the
// earlier ones (KV cache), so nothing is computed twice.
"use strict";

/** W x + b; the rows of W are stored one after another. Four rows at a time, which is faster than one. */
function linear({ weight, bias }, x) {
  const n = x.length, y = new Float32Array(bias.length);
  for (let row = 0; row < y.length; row += 4) {
    const first = row * n, second = first + n, third = second + n, fourth = third + n;
    let a = bias[row], b = bias[row + 1], c = bias[row + 2], d = bias[row + 3];
    for (let i = 0; i < n; i++) {
      a += weight[first + i] * x[i];
      b += weight[second + i] * x[i];
      c += weight[third + i] * x[i];
      d += weight[fourth + i] * x[i];
    }
    y[row] = a;
    y[row + 1] = b;
    y[row + 2] = c;
    y[row + 3] = d;
  }
  return y;
}

function layerNorm({ weight, bias }, x) {
  const mean = x.reduce((sum, value) => sum + value, 0) / x.length;
  const variance = x.reduce((sum, value) => sum + (value - mean) ** 2, 0) / x.length;
  return x.map((value, i) => (value - mean) / Math.sqrt(variance + 1e-5) * weight[i] + bias[i]);
}

function softmax(values) {
  const largest = values.reduce((a, b) => Math.max(a, b));
  const powers = values.map((value) => Math.exp(value - largest));
  const sum = powers.reduce((total, power) => total + power, 0);
  return powers.map((power) => power / sum);
}

/** x times the share of a normal distribution below x, with an error below 1.5e-7 (Abramowitz and Stegun, 7.1.26). */
function gelu(x) {
  const z = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * z);
  const sum = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const above = sum * Math.exp(-z * z) / 2;
  return x * (x > 0 ? 1 - above : above);
}

/** One attention head: numbers `from` to `to` of every vector. Adds the values it looks at to `mixed`. */
function attend(query, keys, values, count, from, to, mixed) {
  const dim = query.length, scores = new Float32Array(count);
  for (let token = 0; token < count; token++) {
    let score = 0;
    for (let i = from; i < to; i++) score += query[i] * keys[token * dim + i];
    scores[token] = score / Math.sqrt(to - from);
  }
  const looks = softmax(scores);
  for (let token = 0; token < count; token++)
    for (let i = from; i < to; i++) mixed[i] += looks[token] * values[token * dim + i];
  return looks;
}

class TelemetryGPT {
  /** `weights` holds all tensors in the order of the PyTorch model, see src/export_web.py. */
  constructor({ vocab_size: vocab, embedding_dim: dim, num_heads: heads, num_layers: layers, block_size: size }, weights) {
    Object.assign(this, { dim, heads, size });
    let used = 0;
    const take = (length) => weights.subarray(used, used += length);
    const layer = (outputs, inputs) => ({ weight: take(outputs * inputs), bias: take(outputs) });
    const norm = () => ({ weight: take(dim), bias: take(dim) });
    this.tokenVectors = take(vocab * dim);
    this.positionVectors = take(size * dim);
    this.blocks = Array.from({ length: layers }, () => ({
      norm1: norm(),
      attention: layer(3 * dim, dim), // query, key and value
      projection: layer(dim, dim),
      norm2: norm(),
      widen: layer(4 * dim, dim),
      narrow: layer(dim, 4 * dim),
    }));
    this.finalNorm = norm();
    this.output = layer(vocab, dim);
    if (used !== weights.length) throw new Error("The weights do not fit the model.");
  }

  /** Read one token. Returns its vector and how much each head, layer by layer, looks at every token so far. */
  read(token, position, cache) {
    const { dim, heads } = this, looks = [];
    const x = this.tokenVectors.slice(token * dim, (token + 1) * dim);
    const add = (change) => change.forEach((value, i) => { x[i] += value; });
    add(this.positionVectors.subarray(position * dim, (position + 1) * dim));
    this.blocks.forEach((block, number) => {
      const { keys, values } = cache[number], mixed = new Float32Array(dim);
      const attention = linear(block.attention, layerNorm(block.norm1, x));
      keys.set(attention.subarray(dim, 2 * dim), position * dim);
      values.set(attention.subarray(2 * dim), position * dim);
      for (let from = 0; from < dim; from += dim / heads)
        looks.push(attend(attention.subarray(0, dim), keys, values, position + 1, from, from + dim / heads, mixed));
      add(linear(block.projection, mixed));
      add(linear(block.narrow, linear(block.widen, layerNorm(block.norm2, x)).map(gelu)));
    });
    return { vector: x, looks };
  }

  /** Read the prompt, then write the most probable next token until <END>. Yields null for every token that was read. */
  *generate(prompt) {
    const cache = this.blocks.map(() => ({
      keys: new Float32Array(this.size * this.dim),
      values: new Float32Array(this.size * this.dim),
    }));
    let last;
    for (const [position, token] of prompt.entries()) {
      last = this.read(token, position, cache);
      yield null;
    }
    for (let position = prompt.length; position < this.size; position++) {
      const probabilities = softmax(linear(this.output, layerNorm(this.finalNorm, last.vector)));
      const token = probabilities.reduce((best, value, id) => value > probabilities[best] ? id : best, 0);
      yield { token, probabilities, looks: last.looks };
      if (token === END) return;
      last = this.read(token, position, cache);
    }
  }
}
