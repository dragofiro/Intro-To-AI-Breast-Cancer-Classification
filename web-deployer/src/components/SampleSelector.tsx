import type { OofSample } from '../types/breakhis.ts';

interface SampleSelectorProps {
  samples: OofSample[];
  selectedIndex: number;
  disabled: boolean;
  onChangeIndex: (index: number) => void;
  onPickRandom: () => void;
}

export function SampleSelector({
  samples,
  selectedIndex,
  disabled,
  onChangeIndex,
  onPickRandom,
}: SampleSelectorProps) {
  return (
    <section className="controls">
      <label htmlFor="oof-sample-select">Select OOF Sample:</label>
      <select
        id="oof-sample-select"
        value={selectedIndex}
        disabled={disabled || samples.length === 0}
        onChange={(e) => onChangeIndex(Number(e.target.value))}
      >
        {samples.map((sample, i) => {
          const fileName = sample.imageRelPath.split('/').pop() ?? sample.imageRelPath;
          const magSuffix = sample.magnification ? ` · ${sample.magnification}` : '';
          return (
            <option key={sample.id} value={i}>
              [{i + 1}] {sample.patientId} — {fileName}
              {magSuffix}
            </option>
          );
        })}
      </select>

      <button
        type="button"
        disabled={disabled || samples.length === 0}
        onClick={onPickRandom}
      >
        Random Sample
      </button>
    </section>
  );
}