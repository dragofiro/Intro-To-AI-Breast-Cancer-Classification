import * as tf from '@tensorflow/tfjs';
import { SUBTYPE_LABELS, type InferenceOutcome } from '../types/breakhis.ts';

let modelPromise: Promise<tf.GraphModel> | null = null;

export function loadClassifierModel(url = '/model/model.json'): Promise<tf.GraphModel> {
  if (!modelPromise) {
    modelPromise = tf.loadGraphModel(url);
  }
  return modelPromise;
}

export async function runImageInference(
  imgEl: HTMLImageElement,
  threshold = 0.5
): Promise<InferenceOutcome> {
  const model = await loadClassifierModel();
  const t0 = performance.now();

  const input = tf.tidy(() => {
    const pixels = tf.browser.fromPixels(imgEl);
    const resized = tf.image.resizeBilinear(pixels, [224, 224]);
    return resized.expandDims(0).toFloat();
  });

  try {
    const rawOut = await model.executeAsync(input);
    const tensors = Array.isArray(rawOut) ? rawOut : [rawOut];

    let malignantProb = 0;
    let subtypeProbs: number[] = [];

    for (const t of tensors) {
      const values = await t.data();
      if (values.length === 1) {
        malignantProb = values[0];
      } else if (values.length === SUBTYPE_LABELS.length) {
        subtypeProbs = Array.from(values);
      }
      t.dispose();
    }

    let predictedSubtype: string | null = null;
    if (subtypeProbs.length === SUBTYPE_LABELS.length) {
      const maxIdx = subtypeProbs.indexOf(Math.max(...subtypeProbs));
      predictedSubtype = SUBTYPE_LABELS[maxIdx] ?? null;
    }

    return {
      malignantProb,
      predictedDiagnosis: malignantProb >= threshold ? 'Malignant' : 'Benign',
      subtypeProbs,
      predictedSubtype,
      elapsedMs: Math.round(performance.now() - t0),
    };
  } finally {
    input.dispose();
  }
}