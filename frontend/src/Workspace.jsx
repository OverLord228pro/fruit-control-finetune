// Обрабатывает новую поставку от выбора снимка до записи результата.
// Во время запроса ввод блокируется, чтобы фото и накладная не разошлись.
import { useEffect, useRef, useState } from "react";
import BatchPassport from "./BatchPassport";
import Comparison from "./Comparison";
import Invoice from "./Invoice";
import Photo from "./Photo";
import { postImage, postJson } from "./api";
import { EMPTY_INVOICE } from "./fruit";
import demoPhoto from "./assets/review-demo.jpg";

export default function Workspace({ openScene }) {
  const [image, setImage] = useState(null);
  const [url, setUrl] = useState("");
  const [mode, setMode] = useState("text");
  const [text, setText] = useState("");
  const [manual, setManual] = useState(EMPTY_INVOICE);
  const [note, setNote] = useState("");
  const [result, setResult] = useState(null);
  const [focusedClass, setFocusedClass] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [editingInvoice, setEditingInvoice] = useState(false);
  const [showLabels, setShowLabels] = useState(true);
  const [zoomOpen, setZoomOpen] = useState(false);
  const photoPanel = useRef(null);
  const picker = useRef(null);
  const zoom = useRef(null);
  const resultPanel = useRef(null);

  useEffect(() => {
    if (!image) return;
    const preview = URL.createObjectURL(image);
    setUrl(preview);
    return () => URL.revokeObjectURL(preview);
  }, [image]);

  function update(setter, value) {
    setter(value);
    setResult(null);
    setFocusedClass(null);
    setError("");
  }

  function choosePhoto(file) {
    if (!file || busy) return;
    if (!/\.(jpe?g|png)$/i.test(file.name)) {
      setError("Выберите изображение JPEG или PNG");
      return;
    }
    update(setImage, file);
    setShowLabels(true);
    setEditingInvoice(false);
  }

  async function loadExample() {
    setBusy("Открываем пример…");
    try {
      const response = await fetch(demoPhoto);
      if (!response.ok) throw new Error("Не удалось открыть пример");
      choosePhoto(new File([await response.blob()], "Пример поставки.jpg", { type: "image/jpeg" }));
      setMode("text");
      setText("4 апельсина");
    } catch (problem) {
      setError(problem.message);
    } finally {
      setBusy("");
    }
  }

  async function analyze(event) {
    event.preventDefault();
    if (!image || busy) return;
    setError("");
    setResult(null);
    setFocusedClass(null);
    setBusy("Проверяем фото…");
    try {
      const expected = mode === "text" ? await postJson("/api/parse", { text })
        : Object.fromEntries(Object.entries(manual).map(([key, value]) => [key, Number(value || 0)]));
      if (Object.values(expected).some((n) => !Number.isSafeInteger(n) || n < 0)) {
        throw new Error("Укажите целые неотрицательные количества");
      }
      const detection = await postImage("/api/detect", image);
      const rows = await postJson("/api/compare", { expected, detection });
      setEditingInvoice(false);
      setResult({ expected, detection, rows });
    } catch (problem) {
      setError(problem.message);
    } finally {
      setBusy("");
    }
  }

  function focusReview(className) {
    const next = className === focusedClass ? null : className;
    setFocusedClass(next);
    if (next) photoPanel.current?.scrollIntoView({ block: "nearest" });
  }

  function openPhoto() {
    zoom.current?.showModal();
    setZoomOpen(true);
  }

  useEffect(() => {
    if (result && matchMedia("(max-width: 860px)").matches) {
      resultPanel.current?.focus({ preventScroll: true });
      resultPanel.current?.scrollIntoView({ block: "start" });
    }
  }, [result]);

  async function save() {
    if (!result || busy) return;
    setBusy("Сохраняем…");
    setError("");
    try {
      const saved = await postImage("/api/scenes", image, {
        result: JSON.stringify(result.detection), expected: JSON.stringify(result.expected), note,
      });
      openScene(saved.id);
    } catch (problem) {
      setError(problem.message);
    } finally {
      setBusy("");
    }
  }

  return (
    <>
      <header className="page-title workspace-title">
        <div><h1>Новая приёмка</h1>
          <p>Сверьте количество фруктов на фото с накладной.</p></div>
        <ol className="workflow" aria-label="Ход приёмки">
          {["Фото", "Накладная", "Сверка"].map((step, index) => (
            <li key={step} aria-current={index === (result && !editingInvoice ? 2 : image ? 1 : 0) ? "step" : undefined}>
              <span>{index + 1}</span>{step}
            </li>
          ))}
        </ol>
      </header>
      <div className="workspace">
        <section className="panel photo-panel" id="review-photo" ref={photoPanel}>
          <div className="panel-heading"><h2>Фото поставки</h2>
            <label className="button secondary upload">{image ? "Заменить фото" : "Выбрать фото"}
              <input type="file" ref={picker} accept="image/jpeg,image/png,.jpg,.jpeg,.png" disabled={!!busy}
                aria-label={image ? "Заменить фото" : "Выбрать фото"}
                onChange={(e) => { choosePhoto(e.target.files[0]); e.target.value = ""; }} />
            </label>
          </div>
          <div className={`upload-stage${dragging ? " drag-over" : ""}`} aria-busy={!!busy}
            onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }}
            onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false); }}
            onDrop={(event) => { event.preventDefault(); setDragging(false); choosePhoto(event.dataTransfer.files[0]); }}>
            {url ? <Photo url={url} detection={result?.detection} focusedClass={focusedClass} showLabels={showLabels} /> :
              <button type="button" className="empty-photo" onClick={() => picker.current?.click()} disabled={!!busy}>
                <span className="upload-icon" aria-hidden="true" />
                <strong>Перетащите фото сюда</strong><span>JPEG или PNG</span>
              </button>}
            {busy === "Проверяем фото…" && <div className="scan-line" aria-hidden="true" />}
          </div>
          {image ? (
            <div className="photo-tools">
              <p className="file-name" title={image.name}>{image.name}</p>
              <button type="button" className="text-button" onClick={openPhoto}>Открыть крупно</button>
              {result && <label className="photo-option"><input type="checkbox" checked={showLabels}
                onChange={(event) => setShowLabels(event.target.checked)} /> Подписи</label>}
            </div>
          ) : (
            <button type="button" className="example-photo" onClick={loadExample} disabled={!!busy}>
              <img src={demoPhoto} alt="" /><span><strong>Попробовать на примере</strong>
                <small>Фото апельсинов и готовая накладная</small></span><span className="example-arrow" aria-hidden="true">→</span>
            </button>
          )}
          {result && <ul className="photo-key" aria-label="Цвета рамок">
            <li className="key-count">В рабочем счёте</li><li className="key-review">На проверку</li>
          </ul>}
          {result?.detection.model === "stage1" && <p className="hint">Демонстрационная модель.</p>}
        </section>
        <div className="work-controls">
          {(!result || editingInvoice) ? (
            <form className="panel invoice-panel" onSubmit={analyze}>
              <Invoice {...{ mode, text, manual }} disabled={!!busy}
                setMode={(v) => update(setMode, v)} setText={(v) => update(setText, v)}
                setManual={(v) => update(setManual, v)} />
              <label className="field">Примечание
                <textarea rows={2} maxLength={1000} value={note} disabled={!!busy}
                  onChange={(e) => setNote(e.target.value)} placeholder="Необязательно" />
              </label>
              <button type="submit" className="button primary" disabled={!image || !!busy}>
                {busy || "Проверить поставку"}
              </button>
              {!image && <p className="hint">Сначала добавьте фото поставки.</p>}
            </form>
          ) : (
            <div className="work-result" ref={resultPanel} tabIndex={-1}>
              <section className="panel result-panel">
                <Comparison rows={result.rows} focusedClass={focusedClass} onFocus={focusReview} />
                <div className="actions result-actions">
                  <button className="button primary save" disabled={!!busy} onClick={save}>Сохранить в историю</button>
                  <button className="text-button" type="button" disabled={!!busy} onClick={() => setEditingInvoice(true)}>К накладной</button>
                </div>
              </section>
              <BatchPassport counts={result.detection.counts} />
            </div>
          )}
          {error && <p className="hint error panel" role="alert">{error}</p>}
        </div>
      </div>
      {url && <dialog className="zoom-dialog" ref={zoom} aria-labelledby="zoom-title"
        onClose={() => setZoomOpen(false)}>
        <div className="panel-heading"><h2 id="zoom-title">Фото поставки</h2>
          {result && <label className="photo-option"><input type="checkbox" checked={showLabels}
            onChange={(event) => setShowLabels(event.target.checked)} /> Подписи</label>}
          <button className="button secondary" type="button" onClick={() => zoom.current?.close()}>Закрыть</button></div>
        {zoomOpen && <Photo url={url} detection={result?.detection} focusedClass={focusedClass} showLabels={showLabels} />}
      </dialog>}
    </>
  );
}
