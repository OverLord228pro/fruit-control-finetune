// Загружает историю и показывает сохранённую сцену с рамками.
// Экспортирует выбранные сцены или всю историю в CSV и JSON.
import { useEffect, useState } from "react";
import BatchPassport from "./BatchPassport";
import Comparison from "./Comparison";
import Photo from "./Photo";
import { request } from "./api";
import { dateLabel } from "./fruit";

function exportUrl(format, selected) {
  const ids = selected.length ? `&ids=${selected.join(",")}` : "";
  return `/api/export?format=${format}${ids}`;
}

export function History({ openScene, newReceipt }) {
  const [records, setRecords] = useState(null);
  const [selected, setSelected] = useState([]);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    request("/api/scenes").then((value) => active && setRecords(value))
      .catch((problem) => active && setError(problem.message));
    return () => { active = false; };
  }, []);

  function toggle(id) {
    setSelected((items) => items.includes(id) ? items.filter((item) => item !== id) : [...items, id]);
  }

  return (
    <>
      <header className="page-title journal-title"><h1>Журнал поставок</h1>
        <button type="button" className="button primary" onClick={newReceipt}>Новая приёмка</button>
      </header>
      <section className="panel">
        {error ? <p className="hint error" role="alert">{error}</p>
          : records === null ? <p role="status">Загружаем историю…</p>
            : records.length === 0 ? <div className="empty-history">
                <h2>Пока нет приёмок</h2>
                <p>Сохранённые фото и результаты сверки будут здесь.</p>
                <button type="button" className="button secondary" onClick={newReceipt}>Начать приёмку</button>
              </div>
              : <>
                <div className="panel-heading">
                  <p>{selected.length ? `Выбрано ${selected.length}` : `Приёмок ${records.length}`}</p>
                  <div className="actions">
                    <a className="button secondary" href={exportUrl("csv", selected)}>Скачать CSV</a>
                    <a className="button secondary" href={exportUrl("json", selected)}>Скачать JSON</a>
                  </div>
                </div>
                <ul className="records">{records.map((item) => (
                  <li key={item.id}>
                    <input type="checkbox" checked={selected.includes(item.id)} onChange={() => toggle(item.id)}
                      aria-label={`Выбрать сцену №${item.id} для экспорта`} />
                    <button className="record" onClick={() => openScene(item.id)}>
                      <img src={item.image_url} alt="" loading="lazy" />
                      <span><strong>Приёмка №{item.id}</strong><br />{dateLabel(item.created_at)}</span>
                      {item.note && <span className="record-note">{item.note}</span>}
                    </button>
                  </li>
                ))}</ul>
              </>}
      </section>
    </>
  );
}

export function Scene({ id, back }) {
  const [scene, setScene] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    request(`/api/scenes/${id}`).then((value) => active && setScene(value))
      .catch((problem) => active && setError(problem.message));
    return () => { active = false; };
  }, [id]);

  return (
    <>
      <button className="button secondary back" onClick={back}>К истории</button>
      {error ? <p className="hint error" role="alert">{error}</p>
        : !scene ? <p role="status">Загружаем сцену…</p>
          : <>
            <header className="page-title"><h1>Приёмка №{scene.id}</h1>
              <p>{dateLabel(scene.created_at)}</p></header>
            <div className="workspace">
              <section className="panel">
                <Photo url={scene.image_url} detection={scene.detection} />
                {scene.note && <p className="note">{scene.note}</p>}
              </section>
              <div className="work-controls">
                <section className="panel">
                  <Comparison rows={scene.comparison} />
                  <div className="actions">
                    <a className="button secondary" href={exportUrl("csv", [id])}>Скачать CSV</a>
                    <a className="button secondary" href={exportUrl("json", [id])}>Скачать JSON</a>
                  </div>
                </section>
                <BatchPassport counts={scene.detection.counts} />
              </div>
            </div>
          </>}
    </>
  );
}
