// Принимает накладную текстом или через четыре числовых поля.
// Разбор текста выполняет Python-парсер через API.
import { FRUITS } from "./fruit";

export default function Invoice({ mode, setMode, text, setText, manual, setManual, disabled }) {
  return (
    <section>
      <h2>Накладная</h2>
      <div className="segment" aria-label="Способ ввода">
        <button type="button" aria-pressed={mode === "text"} disabled={disabled}
          onClick={() => setMode("text")}>Текстом</button>
        <button type="button" aria-pressed={mode === "manual"} disabled={disabled}
          onClick={() => setMode("manual")}>По полям</button>
      </div>
      {mode === "text" ? (
        <label className="field">Ожидаемое количество
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={3}
            maxLength={500} placeholder="4 яблока, 3 груши, 5 бананов" disabled={disabled} />
        </label>
      ) : (
        <div className="invoice-grid">{Object.entries(FRUITS).map(([key, title]) => (
          <label key={key} className="field">{title}
            <input type="number" min="0" step="1" inputMode="numeric"
              value={manual[key]} disabled={disabled}
              onChange={(e) => setManual({ ...manual, [key]: e.target.value })} />
          </label>
        ))}</div>
      )}
    </section>
  );
}
