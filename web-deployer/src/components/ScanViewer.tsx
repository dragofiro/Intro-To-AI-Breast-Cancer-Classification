import { useRef } from 'react';
import type {
  DiagnosisLabel,
  InferenceOutcome,
  OofSample,
} from '../types/breakhis.ts';

interface ScanViewerProps {
  sample: OofSample;
  outcome: InferenceOutcome | null;
  loadingInference: boolean;
  onImageLoaded: (img: HTMLImageElement) => void;
}

export function ScanViewer({
  sample,
  outcome,
  loadingInference,
  onImageLoaded,
}: ScanViewerProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);

  const groundTruth: DiagnosisLabel =
    sample.trueMalignant === 1 ? 'Malignant' : 'Benign';

  const modelRight =
    outcome !== null && outcome.predictedDiagnosis === groundTruth;

  return (
    <section className="viewer-grid">
      <div className="panel">
        <img
          ref={imgRef}
          src={`/images/${sample.imageRelPath}`}
          alt={`${sample.patientId} histopathology slide`}
          crossOrigin="anonymous"
          onLoad={() => {
            if (imgRef.current) onImageLoaded(imgRef.current);
          }}
        />
        <p className="meta-line">
          <strong>Patient:</strong> {sample.patientId}
          {sample.magnification ? ` · ${sample.magnification}` : ''}
          {sample.fold ? ` · Fold ${sample.fold}` : ''}
        </p>
        <p className="path-line">{sample.imageRelPath}</p>
      </div>

      <div className="panel">
        <h2>Classification Check</h2>

        <div className="row">
          <span>Ground Truth</span>
          <span className={`pill ${groundTruth.toLowerCase()}`}>{groundTruth}</span>
        </div>

        {loadingInference && (
          <p className="muted">Running client-side inference...</p>
        )}

        {!loadingInference && outcome && (
          <>
            <div className="row">
              <span>Live Model Prediction</span>
              <span className={`pill ${outcome.predictedDiagnosis.toLowerCase()}`}>
                {outcome.predictedDiagnosis} ({(outcome.malignantProb * 100).toFixed(1)}%)
              </span>
            </div>

            {sample.csvPredProb !== undefined && (
              <div className="row">
                <span>OOF CSV Probability</span>
                <span>{(sample.csvPredProb * 100).toFixed(1)}%</span>
              </div>
            )}

            {outcome.predictedSubtype && (
              <div className="row">
                <span>Subtype</span>
                <span>{outcome.predictedSubtype}</span>
              </div>
            )}

            <div className={`verdict ${modelRight ? 'right' : 'wrong'}`}>
              {modelRight ? 'MODEL RIGHT' : 'MODEL WRONG'}
              <span className="ms">{outcome.elapsedMs} ms</span>
            </div>
          </>
        )}
      </div>
    </section>
  );
}