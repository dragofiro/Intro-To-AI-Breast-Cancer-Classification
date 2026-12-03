import Papa from 'papaparse';
import type {
  OofSample,
  PatientSummaryRecord,
  RawOofRow,
  RawPatientRow,
} from '../types/breakhis.ts';

function parseCsv<T>(url: string): Promise<T[]> {
  return fetch(url).then((res) => {
    if (!res.ok) {
      throw new Error(`Could not load ${url} (${res.status})`);
    }
    return res.text().then(
      (csvText) =>
        new Promise<T[]>((resolve, reject) => {
          Papa.parse<T>(csvText, {
            header: true,
            skipEmptyLines: true,
            complete: (parsed) => resolve(parsed.data),
            error: (err: Error) => reject(err),
          });
        })
    );
  });
}

function normalizeImagePath(raw: RawOofRow): string {
  const candidate =
    raw.image_path ?? raw.filepath ?? raw.file_path ?? raw.path ?? raw.filename ?? '';
  const cleaned = candidate.replace(/\\/g, '/').replace(/^\.?\//, '');
  const prefix = 'BreaKHis_v1/histology_slides/breast/';
  return cleaned.startsWith(prefix) ? cleaned.slice(prefix.length) : cleaned;
}

function inferPatientId(raw: RawOofRow, relPath: string): string {
  const explicit = raw.patient_id ?? raw.patient;
  if (explicit && explicit.trim().length > 0) {
    return explicit.trim();
  }
  const match = relPath.match(/(SOB_[BM]_[A-Z]+_\d+-[A-Z0-9]+)/);
  return match ? match[1] : 'unknown_patient';
}

function inferMagnification(relPath: string): string | undefined {
  const match = relPath.match(/\/(40X|100X|200X|400X)\//);
  return match ? match[1] : undefined;
}

function toBinary(val: number | string | undefined): 0 | 1 {
  if (typeof val === 'number') return val >= 0.5 ? 1 : 0;
  if (typeof val === 'string') {
    const lower = val.trim().toLowerCase();
    if (lower === '1' || lower === 'malignant') return 1;
  }
  return 0;
}

function toOptionalNumber(val: number | string | undefined): number | undefined {
  if (val === undefined || val === '') return undefined;
  const num = Number(val);
  return Number.isFinite(num) ? num : undefined;
}

export async function loadBreakHisData(): Promise<{
  samples: OofSample[];
  patients: Map<string, PatientSummaryRecord>;
}> {
  const [rawOof, rawPatients] = await Promise.all([
    parseCsv<RawOofRow>('/data/oof_predictions.csv'),
    parseCsv<RawPatientRow>('/data/patient_predictions.csv'),
  ]);

  const samples: OofSample[] = rawOof
    .map((row, idx) => {
      const imageRelPath = normalizeImagePath(row);
      const patientId = inferPatientId(row, imageRelPath);
      return {
        id: `${patientId}-${idx}`,
        imageRelPath,
        patientId,
        fold: row.fold !== undefined ? String(row.fold) : undefined,
        magnification: row.magnification ?? inferMagnification(imageRelPath),
        trueMalignant: toBinary(
          row.true_malignant ?? row.true_label ?? row.y_true ?? row.label
        ),
        csvPredProb: toOptionalNumber(
          row.pred_malignant_prob ?? row.pred_prob ?? row.y_pred
        ),
      };
    })
    .filter((s) => s.imageRelPath.length > 0);

  const patients = new Map<string, PatientSummaryRecord>();
  for (const p of rawPatients) {
    const pid = (p.patient_id ?? p.patient ?? '').trim();
    const prob = toOptionalNumber(p.pred_malignant_prob ?? p.pred_prob ?? p.y_pred);
    if (pid && prob !== undefined) {
      patients.set(pid, {
        patientId: pid,
        trueMalignant: toBinary(p.true_malignant ?? p.true_label ?? p.y_true),
        predProb: prob,
        numImages: toOptionalNumber(p.num_images ?? p.n_images),
      });
    }
  }

  return { samples, patients };
}