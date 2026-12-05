// Показывает найденные и ожидаемые количества по классам.
// Сомнительные рамки отдельно подсказывают переснять фото.
import { FRUITS } from "./fruit";

export default function Comparison({ rows }) {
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
              <td><span className={row.status === "совпадает" ? "ok" : "review"}>{row.status}</span></td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {rows.some((row) => row.uncertain > 0) && (
        <p className="hint warning">Есть сомнительные рамки — переснимите фото. Жёлтые рамки не вошли в счёт.</p>
      )}
    </section>
  );
}
