import { useCallback, useEffect, useState } from 'react';
import { SampleSelector } from './components/SampleSelector.tsx';
import { ScanViewer } from './components/ScanViewer.tsx';
import { PatientSummary } from './components/PatientSummary.tsx';
import { loadBreakHisData } from './utils/csvLoader.ts';
import { loadClassifierModel, runImageInference } from './utils/tfClassifier.ts';
import type {
  InferenceOutcome,
  OofSample,
  PatientSummaryRecord,
} from './types/breakhis.ts';
import './App.css';

export function App() {
  const [samples, setSamples] = useState<OofSample[]>([]);
  const [patients, setPatients] = useState<Map<string, PatientSummaryRecord>>(
    new Map()
  );
  const [selectedIndex, setSelectedIndex] = useState<number>(0);
  const [outcome, setOutcome] = useState<InferenceOutcome | null>(null);
  const [loadingInference, setLoadingInference] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    Promise.all([loadBreakHisData(), loadClassifierModel()])
      .then(([dataset]) => {
        if (!active) return;
        setSamples(dataset.samples);
        setPatients(dataset.patients);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load web assets.');
      });

    return () => {
      active = false;
    };
  }, []);

  const handleImageLoaded = useCallback(async (imgEl: HTMLImageElement) => {
    setLoadingInference(true);
    setError(null);
    try {
      const res = await runImageInference(imgEl);
      setOutcome(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Inference error.');
    } finally {
      setLoadingInference(false);
    }
  }, []);

  const handlePickRandom = useCallback(() => {
    if (samples.length <= 1) return;
    let next = selectedIndex;
    while (next === selectedIndex) {
      next = Math.floor(Math.random() * samples.length);
    }
    setOutcome(null);
    setSelectedIndex(next);
  }, [samples.length, selectedIndex]);

  const currentSample = samples[selectedIndex];
  const currentPatient = currentSample
    ? patients.get(currentSample.patientId)
    : undefined;

  return (
    <main className="container">
      <header className="header">
        <h1>BreaKHis Classifier Web Deployer</h1>
        <p>In-browser evaluation against ground truth &amp; OOF / patient CSVs</p>
      </header>

      {error && <div className="error-box">{error}</div>}

      <SampleSelector
        samples={samples}
        selectedIndex={selectedIndex}
        disabled={loadingInference}
        onChangeIndex={(idx) => {
          setOutcome(null);
          setSelectedIndex(idx);
        }}
        onPickRandom={handlePickRandom}
      />

      {currentSample && (
        <>
          <ScanViewer
            sample={currentSample}
            outcome={outcome}
            loadingInference={loadingInference}
            onImageLoaded={(img) => {
              void handleImageLoaded(img);
            }}
          />
          <PatientSummary patient={currentPatient} />
        </>
      )}
    </main>
  );
}

export default App;