import type { PatientSummaryRecord } from '../types/breakhis.ts';

interface PatientSummaryProps {
  patient: PatientSummaryRecord | undefined;
}

export function PatientSummary({ patient }: PatientSummaryProps) {
  if (!patient) return null;

  const truth = patient.trueMalignant === 1 ? 'Malignant' : 'Benign';
  const pred = patient.predProb >= 0.5 ? 'Malignant' : 'Benign';
  const isRight = truth === pred;

  return (
    <section className="patient-card">
      <h3>Patient Summary ({patient.patientId})</h3>
      <p>
        True Label: <strong>{truth}</strong> · Patient Score:{' '}
        <strong>{(patient.predProb * 100).toFixed(1)}%</strong> ({pred}) · Verdict:{' '}
        <strong className={isRight ? 'ok-text' : 'err-text'}>
          {isRight ? 'Right' : 'Wrong'}
        </strong>
        {patient.numImages !== undefined ? ` · ${patient.numImages} slides` : ''}
      </p>
    </section>
  );
}