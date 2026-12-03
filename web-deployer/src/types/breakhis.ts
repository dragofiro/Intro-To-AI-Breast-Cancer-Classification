export type DiagnosisLabel = 'Benign' | 'Malignant';

export const SUBTYPE_LABELS: readonly string[] = [
  'Adenosis',
  'Fibroadenoma',
  'Phyllodes Tumor',
  'Tubular Adenoma',
  'Ductal Carcinoma',
  'Lobular Carcinoma',
  'Mucinous Carcinoma',
  'Papillary Carcinoma',
] as const;

export interface RawOofRow {
  image_path?: string;
  filepath?: string;
  file_path?: string;
  path?: string;
  filename?: string;
  patient_id?: string;
  patient?: string;
  fold?: number | string;
  magnification?: string;
  true_label?: number | string;
  true_malignant?: number | string;
  label?: number | string;
  y_true?: number | string;
  pred_prob?: number | string;
  pred_malignant_prob?: number | string;
  y_pred?: number | string;
}

export interface OofSample {
  id: string;
  imageRelPath: string;
  patientId: string;
  fold?: string;
  magnification?: string;
  trueMalignant: 0 | 1;
  csvPredProb?: number;
}

export interface RawPatientRow {
  patient_id?: string;
  patient?: string;
  true_label?: number | string;
  true_malignant?: number | string;
  y_true?: number | string;
  pred_prob?: number | string;
  pred_malignant_prob?: number | string;
  y_pred?: number | string;
  n_images?: number | string;
  num_images?: number | string;
}

export interface PatientSummaryRecord {
  patientId: string;
  trueMalignant: 0 | 1;
  predProb: number;
  numImages?: number;
}

export interface InferenceOutcome {
  malignantProb: number;
  predictedDiagnosis: DiagnosisLabel;
  subtypeProbs: number[];
  predictedSubtype: string | null;
  elapsedMs: number;
}