// Справочная оценка партии по рабочему счёту модели и порциям FDA.
import { FRUITS } from "./fruit";

const REFERENCE = "https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version";
const PORTIONS = {
  apple: { grams: 242, kcal: 130, color: "#d85e4f" },
  banana: { grams: 126, kcal: 110, color: "#f1bd42" },
  pear: { grams: 166, kcal: 100, color: "#96aa58" },
  orange: { grams: 154, kcal: 80, color: "#ef872e" },
};
const number = new Intl.NumberFormat("ru-RU");
const mass = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });

export default function BatchPassport({ counts }) {
  const rows = Object.entries(PORTIONS).map(([fruit, serving]) => ({
    fruit, pieces: counts[fruit] || 0, ...serving,
  })).filter((row) => row.pieces > 0);
  const grams = rows.reduce((total, row) => total + row.grams * row.pieces, 0);
  const kcal = rows.reduce((total, row) => total + row.kcal * row.pieces, 0);

  return (
    <aside className="passport" aria-labelledby="passport-title">
      <h2 id="passport-title">Паспорт партии</h2>
      {rows.length ? <>
        <div className="passport-mass"><strong>≈ {mass.format(grams / 1000)}</strong> кг</div>
        <p>Оценка съедобной массы</p>
        <div className="fruit-balance" aria-hidden="true">
          {rows.map((row) => <span key={row.fruit} style={{ backgroundColor: row.color, flexGrow: row.grams * row.pieces }} />)}
        </div>
        <ul className="fruit-mix" aria-label="Состав партии">
          {rows.map((row) => <li key={row.fruit}><i style={{ backgroundColor: row.color }} />
            <span>{FRUITS[row.fruit]}</span><strong>{number.format(row.pieces)} шт.</strong>
          </li>)}
        </ul>
        <details>
          <summary>Справочно для меню</summary>
          <p>Около <strong>{number.format(kcal)} ккал</strong> во всей партии.</p>
          <p>Расчёт по рабочим рамкам и типовым порциям. Фактическую массу покажут весы. <a href={REFERENCE} target="_blank" rel="noreferrer">Таблица FDA</a></p>
        </details>
      </> : <p>Здесь появится состав партии, когда модель найдёт фрукты.</p>}
    </aside>
  );
}
