import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Readable, Writable } from "node:stream";
import test from "node:test";
import { createRunner, serveRequests } from "../mask_runtime/inference.mjs";

class Tensor {
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims });
  }
  dispose() {
    this.disposed = true;
  }
}

function fixture(backend, { requireReleasedPixels = false, failLabels = false } = {}) {
  const batches = [];
  const allocations = [];
  let encodings = 0;
  let fail = false;
  let inputPixels;
  const tensor = (data, dims) => {
    const value = new Tensor("float32", new Float32Array(data), dims);
    allocations.push(value);
    return value;
  };
  const model = async ({ input_points: points }) => {
    if (requireReleasedPixels) {
      assert.ok(
        inputPixels.disposed,
        "encoder input must be freed before the decoder starts",
      );
    }
    const count = points.length;
    batches.push(count);
    if (fail) throw new Error("CUDA out of memory");
    await model.sessions.decoder.run();
    return {
      iou_scores: tensor(Array.from({ length: count }, () => [0.1, 0.9, 0.2]).flat(), [
        1,
        count,
        3,
      ]),
      pred_masks: tensor(Array.from({ length: count }, () => [0, 1, 0]).flat(), [
        1,
        count,
        3,
        1,
        1,
      ]),
    };
  };
  model.sessions = {
    encoder: { run: async () => {} },
    decoder: { run: async () => {} },
  };
  model.get_image_embeddings = async () => {
    encodings++;
    await model.sessions.encoder.run();
    return { embeddings: tensor([0], [1]) };
  };
  const processor = async () => {
    inputPixels = tensor([0], [1]);
    return {
      pixel_values: inputPixels,
      original_sizes: [[1, 1]],
      reshaped_input_sizes: [[1, 1]],
    };
  };
  const promptTensor = (value) => {
    value.dispose = function () {
      this.disposed = true;
    };
    allocations.push(value);
    return value;
  };
  processor.reshape_input_points = (value) => promptTensor(value[0]);
  processor.image_processor = {
    add_input_labels: (value) => {
      if (failLabels) throw new Error("label allocation failed");
      return promptTensor(value);
    },
  };
  processor.post_process_masks = async (value, original, reshaped, options) => {
    assert.equal(options.binarize, backend === "sam3_onnx");
    return [tensor(value.data, value.dims.slice(1))];
  };
  const run = createRunner(
    { model, processor, Tensor, RawImage: { read: async () => ({}) } },
    backend,
    "cuda",
  );
  return {
    run,
    batches,
    allocations,
    encodings: () => encodings,
    fail: () => {
      fail = true;
    },
  };
}

const directory = fs.mkdtempSync(path.join(os.tmpdir(), "node-mask-test-"));
try {
  const manifest = path.join(directory, "manifest.jsonl");
  fs.writeFileSync(
    manifest,
    [0, 1, 2]
      .map((id) =>
        JSON.stringify({ sample_id: String(id), image: "fixture.jpg", point: [0, 0] }),
      )
      .join("\n"),
  );
  for (const backend of ["sam3_onnx", "slimsam_js"]) {
    const f = fixture(backend);
    const request = {
      manifest,
      output: path.join(directory, backend + ".jsonl"),
      dataset_root: directory,
      batch_size: 2,
    };
    await f.run(request);
    assert.deepEqual(f.batches, [2, 1]);
    const rows = fs
      .readFileSync(request.output, "utf8")
      .trim()
      .split("\n")
      .map(JSON.parse);
    assert.deepEqual(
      rows.map((row) => row.prediction),
      Array(3).fill({ size: [1, 1], counts: [0, 1] }),
    );
    assert.ok(rows.every((row) => row.forward_latency_s >= 0));
    await f.run(request);
    assert.equal(f.encodings(), 1, "completed output must not be inferred twice");
    await f.run({
      ...request,
      output: path.join(directory, backend + "_second.jsonl"),
    });
    assert.equal(f.encodings(), 2);
    assert.deepEqual(
      f.batches,
      [2, 1, 2, 1],
      "one resident runner serves multiple requests",
    );
    f.fail();
    await assert.rejects(
      f.run({ ...request, output: path.join(directory, backend + "_oom.jsonl") }),
      /out of memory/,
    );
    assert.deepEqual(
      f.batches,
      [2, 1, 2, 1, 2],
      "OOM must not retry with another batch size",
    );
    assert.ok(
      f.allocations.every((value) => value.disposed),
      "temporary tensors must be released",
    );
  }
  await test("encoder pixels are freed before prompt decoding", async () => {
    const f = fixture("sam3_onnx", { requireReleasedPixels: true });
    await f.run({
      manifest,
      output: path.join(directory, "early_release.jsonl"),
      dataset_root: directory,
      batch_size: 2,
    });
  });
  await test("label allocation errors release points and encoder tensors", async () => {
    const f = fixture("sam3_onnx", { failLabels: true });
    await assert.rejects(
      f.run({
        manifest,
        output: path.join(directory, "label_failure.jsonl"),
        dataset_root: directory,
        batch_size: 2,
      }),
      /label allocation failed/,
    );
    assert.ok(
      f.allocations.every((value) => value.disposed),
      "failed label creation must not leak points",
    );
  });
  let text = "";
  const output = new Writable({
    write(chunk, encoding, callback) {
      text += chunk;
      callback();
    },
  });
  const run = async (request) => {
    if (request.id === "bad") throw new Error("request failed");
    return { instances: 3 };
  };
  await serveRequests(
    run,
    Readable.from(['{"id":"bad"}\n', '{"id":"good"}\n']),
    output,
  );
  assert.deepEqual(text.trim().split("\n").map(JSON.parse), [
    { id: "bad", ok: false, error: "request failed" },
    { id: "good", ok: true, instances: 3 },
  ]);
  console.log(
    "PASS: both ONNX mask shapes, fixed batches, resume, resident requests and protocol errors",
  );
} finally {
  fs.rmSync(directory, { recursive: true });
}
