// Показывает найденные и ожидаемые количества по классам.
// В новой приёмке открывает проверку спорных рамок выбранного фрукта.
import { FRUITS } from "./fruit";

function reviewText({ expected, found, uncertain }) {
  const missing = expected - found;
  if (missing > uncertain) {
    return `Даже со всеми спорными рамками до накладной не хватает ${missing - uncertain}. Проверьте этот фрукт в поставке или переснимите фото.`;
  }
  if (missing > 0) {
    return `В рабочем счёте ${found}. Для сверки выделенных рамок нужно подтвердить ${missing} из ${uncertain}.`;
  }
  if (missing === 0) {
    return `Уверенный счёт уже совпадает. Дополнительные ${uncertain} спорных рамок могут оказаться излишком.`;
  }
  return `Уверенных находок уже на ${-missing} больше, чем в накладной. Сверьте количество вручную.`;
}

export default function Comparison({ rows, focusedClass, onFocus }) {
  const focused = rows.find((row) => row.class_name === focusedClass);
  const hasDifference = rows.some((row) => row.found !== row.expected);
  return (
    <section className="comparison" aria-label="Сверка с накладной">
      <h2>Сверка с накладной</h2>
      <p className={`comparison-status ${hasDifference ? "review" : "ok"}`}>
        {hasDifference ? "Есть расхождения" : "Сходится с накладной"}
      </p>
      <div className="table-scroll">
        <table>
          <thead><tr><th scope="col">Фрукт</th><th scope="col" title="По накладной">По накл.</th><th scope="col">На фото</th><th scope="col">Разница</th></tr></thead>
          <tbody>{rows.map((row) => {
            const delta = row.found - row.expected;
            return (
              <tr key={row.class_name}>
                <th scope="row">{FRUITS[row.class_name]}
                  {onFocus && row.uncertain > 0 && (
                    <button type="button" className="review-link"
                      aria-label={`Спорные рамки для класса «${FRUITS[row.class_name]}»`}
                      aria-controls="review-photo" aria-pressed={focusedClass === row.class_name}
                      onClick={() => onFocus(row.class_name)}>
                      {focusedClass === row.class_name ? "Показать все рамки" : `Спорные рамки (${row.uncertain})`}
                    </button>
                  )}
                </th>
                <td>{row.expected}</td><td>{row.found}</td>
                <td>
                  <span title={row.status} className={`difference ${delta ? "review" : ""}`}>
                    {delta ? `${delta > 0 ? "+" : "−"}${Math.abs(delta)}` : "0"}
                  </span>
                </td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
      {focused && <p className="hint" role="status">{reviewText(focused)}</p>}
      {!focused && rows.some((row) => row.uncertain > 0) && (
        <p className="hint warning">Жёлтые рамки не вошли в счёт. Откройте спорные рамки нужного фрукта.</p>
      )}
    </section>
  );
}
