// Transformers.js prediction. Ground truth and scoring stay in Python.
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const dispose = (values) => {
  for (const value of values) value?.dispose?.();
};

function encode(values, offset, height, width) {
  const counts = [];
  let previous = false;
  let count = 0;
  // COCO RLE is column-major; model tensors are row-major.
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const bit = values[offset + y * width + x] > 0;
      if (bit === previous) count++;
      else {
        counts.push(count);
        count = 1;
        previous = bit;
      }
    }
  }
  counts.push(count);
  return { size: [height, width], counts };
}

async function decodeMasks(processor, Tensor, out, inputs, count, backend) {
  const scores = out.iou_scores.data;
  const candidates = out.iou_scores.dims.at(-1);
  const h = out.pred_masks.dims.at(-2);
  const w = out.pred_masks.dims.at(-1);
  const area = h * w;
  const selected = new Float32Array(count * area);
  const bestCandidates = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    let best = 0;
    for (let k = 1; k < candidates; k++) {
      if (scores[i * candidates + k] > scores[i * candidates + best]) best = k;
    }
    bestCandidates[i] = best;
    selected.set(
      out.pred_masks.data.subarray(
        (i * candidates + best) * area,
        (i * candidates + best + 1) * area,
      ),
      i * area,
    );
  }
  // The tracker and SlimSAM retain their original postprocessing shapes.
  const tracker = backend === "sam3_onnx";
  const low = tracker ? null : new Tensor("float32", selected, [1, count, 1, h, w]);
  let full;
  try {
    [full] = await processor.post_process_masks(
      tracker ? out.pred_masks : low,
      inputs.original_sizes,
      inputs.reshaped_input_sizes,
      { binarize: tracker },
    );
    const height = full.dims.at(-2);
    const width = full.dims.at(-1);
    return Array.from({ length: count }, (_, i) => {
      const offset =
        (tracker ? i * candidates + bestCandidates[i] : i) * height * width;
      return encode(full.data, offset, height, width);
    });
  } finally {
    dispose([low, full]);
  }
}

export function createRunner({ processor, model, RawImage, Tensor }, backend, device) {
  let forwardSeconds = 0;
  // ORT resolves after host outputs are ready, including CUDA work.
  for (const session of Object.values(model.sessions)) {
    const run = session.run.bind(session);
    session.run = async (...args) => {
      const begin = process.hrtime.bigint();
      const result = await run(...args);
      forwardSeconds += Number(process.hrtime.bigint() - begin) / 1e9;
      return result;
    };
  }

  async function predictGroup(group, datasetRoot, batchSize, emit) {
    const image = await RawImage.read(path.join(datasetRoot, group[0].image));
    const inputs = await processor(image);
    let embeddings;
    let pixels = inputs.pixel_values;
    try {
      forwardSeconds = 0;
      embeddings = await model.get_image_embeddings(inputs);
      let encoderSeconds = forwardSeconds;
      pixels.dispose?.();
      pixels = null;
      for (let begin = 0; begin < group.length; begin += batchSize) {
        const batch = group.slice(begin, begin + batchSize);
        let points, labels, out;
        try {
          points = processor.reshape_input_points(
            [batch.map((item) => [[...item.point]])],
            inputs.original_sizes,
            inputs.reshaped_input_sizes,
          );
          labels = processor.image_processor.add_input_labels(
            [batch.map(() => [1])],
            points,
          );
          forwardSeconds = 0;
          out = await model({
            ...embeddings,
            input_points: points,
            input_labels: labels,
          });
          const seconds = encoderSeconds + forwardSeconds;
          const masks = await decodeMasks(
            processor,
            Tensor,
            out,
            inputs,
            batch.length,
            backend,
          );
          batch.forEach((item, i) =>
            emit({
              sample_id: item.sample_id,
              original: item.original,
              prediction: masks[i],
              forward_latency_s: seconds / batch.length,
            }),
          );
          encoderSeconds = 0;
        } finally {
          dispose([
            points,
            labels,
            out?.pred_masks,
            out?.iou_scores,
            out?.object_score_logits,
          ]);
        }
      }
    } finally {
      dispose([pixels, ...Object.values(embeddings ?? {})]);
    }
  }

  return async function run({
    manifest,
    output,
    dataset_root: datasetRoot,
    batch_size: batchSize,
  }) {
    if (!Number.isInteger(batchSize) || batchSize < 1)
      throw new Error("Invalid batch size");
    const completed = new Set();
    if (fs.existsSync(output)) {
      for await (const line of readline.createInterface({
        input: fs.createReadStream(output),
        crlfDelay: Infinity,
      })) {
        if (line.trim()) completed.add(JSON.parse(line).sample_id);
      }
    }
    console.error(
      `Resume: ${completed.size} instances; device=${device}; batch=${batchSize}`,
    );
    const handle = fs.openSync(output, "a");
    let processed = 0;
    const started = Date.now();
    const emit = (record) => {
      fs.writeSync(handle, JSON.stringify(record) + "\n");
      completed.add(record.sample_id);
      processed++;
    };
    const flushGroup = async (group) => {
      const pending = group.filter((item) => !completed.has(item.sample_id));
      if (!pending.length) return;
      await predictGroup(pending, datasetRoot, batchSize, emit);
      fs.fsyncSync(handle);
      const rate = processed / ((Date.now() - started) / 1000);
      process.stderr.write(
        `\r${completed.size} instances; ${rate.toFixed(2)} instances/s`,
      );
    };
    try {
      let group = [];
      for await (const line of readline.createInterface({
        input: fs.createReadStream(manifest),
        crlfDelay: Infinity,
      })) {
        if (!line.trim()) continue;
        const item = JSON.parse(line);
        if (group.length && group[0].image !== item.image) {
          await flushGroup(group);
          group = [];
        }
        group.push(item);
      }
      if (group.length) await flushGroup(group);
    } finally {
      fs.fsyncSync(handle);
      fs.closeSync(handle);
    }
    console.error(`\nCompleted ${completed.size} instances.`);
    return { instances: completed.size, output };
  };
}

export async function serveRequests(run, input, output) {
  for await (const line of readline.createInterface({ input, crlfDelay: Infinity })) {
    if (!line.trim()) continue;
    let id = null;
    let response;
    try {
      const request = JSON.parse(line);
      id = request.id;
      response = { id, ok: true, ...(await run(request)) };
    } catch (error) {
      console.error(error.stack ?? error);
      response = { id, ok: false, error: String(error.message ?? error) };
    }
    output.write(JSON.stringify(response) + "\n");
  }
}

async function main() {
  const args = process.argv.slice(2);
  const worker = args[0] === "--worker";
  const [modelDir, backend, device] = worker
    ? args.slice(1)
    : [args[0], args[4], args[5]];
  if (worker) console.log = console.error;
  const { AutoProcessor, RawImage, SamModel, Sam3TrackerModel, Tensor } = await import(
    "@huggingface/transformers"
  );
  const processor = await AutoProcessor.from_pretrained(modelDir, {
    local_files_only: true,
  });
  const Model = backend === "sam3_onnx" ? Sam3TrackerModel : SamModel;
  const model = await Model.from_pretrained(modelDir, {
    local_files_only: true,
    device,
    dtype: "fp32",
  });
  const run = createRunner({ processor, model, RawImage, Tensor }, backend, device);
  if (worker) await serveRequests(run, process.stdin, process.stdout);
  else
    await run({
      dataset_root: args[1],
      manifest: args[2],
      output: args[3],
      batch_size: Number(args[6]),
    });
  // Outputs are synced. Explicit exit avoids the ORT CUDA destructor fault.
  process.exit(0);
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  main().catch((error) => {
    console.error(error.stack ?? error);
    process.exitCode = 1;
  });
}
