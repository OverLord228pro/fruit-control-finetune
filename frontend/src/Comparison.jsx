// Показывает найденные и ожидаемые количества по классам.
// В новой приёмке открывает проверку спорных рамок выбранного фрукта.
import { FRUITS } from "./fruit";

function reviewText({ expected, found, uncertain }) {
  const missing = expected - found;
  if (missing > uncertain) {
    return `Даже со всеми спорными рамками до накладной не хватает ${missing - uncertain}. Проверьте этот фрукт в поставке или переснимите фото.`;
  }
  if (missing > 0) {
    return `Уверенных рамок ${found}. Для совпадения с накладной нужно подтвердить ${missing} из ${uncertain} спорных.`;
  }
  if (missing === 0) {
    return `Уверенный счёт уже совпадает. Дополнительные ${uncertain} спорных рамок могут оказаться излишком.`;
  }
  return `Уверенных находок уже на ${-missing} больше, чем в накладной. Сверьте количество вручную.`;
}

export default function Comparison({ rows, focusedClass, onFocus }) {
  const focused = rows.find((row) => row.class_name === focusedClass);
  return (
    <section className="comparison" aria-label="Сверка с накладной">
      <h2>Сверка с накладной</h2>
      <div className="table-scroll">
        <table>
          <thead><tr><th>Фрукт</th><th>Ожидалось</th><th>Найдено</th><th>Статус</th></tr></thead>
          <tbody>{rows.map((row) => (
            <tr key={row.class_name}>
              <th scope="row">{FRUITS[row.class_name]}</th>
              <td>{row.expected}</td><td>{row.found}</td>
              <td>
                <span className={row.status === "совпадает" ? "ok" : "review"}>{row.status}</span>
                {onFocus && row.uncertain > 0 && (
                  <button type="button" className="review-link"
                    aria-label={`Спорные рамки для класса «${FRUITS[row.class_name]}»`}
                    aria-controls="review-photo" aria-pressed={focusedClass === row.class_name}
                    onClick={() => onFocus(row.class_name)}>
                    {focusedClass === row.class_name ? "Показать все рамки" : `Спорные рамки (${row.uncertain})`}
                  </button>
                )}
              </td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {focused && <p className="hint" role="status">{reviewText(focused)}</p>}
      {!focused && rows.some((row) => row.uncertain > 0) && (
        <p className="hint warning">Есть сомнительные рамки — переснимите фото. Жёлтые рамки не вошли в счёт.</p>
      )}
    </section>
  );
}
