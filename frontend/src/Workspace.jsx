// Обрабатывает новую поставку от выбора снимка до записи результата.
// Во время запроса ввод блокируется, чтобы фото и накладная не разошлись.
import { useEffect, useRef, useState } from "react";
import BatchPassport from "./BatchPassport";
import Comparison from "./Comparison";
import Invoice from "./Invoice";
import Photo from "./Photo";
import { postImage, postJson } from "./api";
import { EMPTY_INVOICE } from "./fruit";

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
  const photoPanel = useRef(null);
  const picker = useRef(null);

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
      <header className="page-title workspace-title"><h1>Новая приёмка</h1>
        <p>Загрузите фото поставки и сверьте фрукты с накладной.</p></header>
      <form className="workspace" onSubmit={analyze}>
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
            {url ? <Photo url={url} detection={result?.detection} focusedClass={focusedClass} /> :
              <button type="button" className="empty-photo" onClick={() => picker.current?.click()} disabled={!!busy}>
                <span className="focus-mark" aria-hidden="true"><i /></span>
                <strong>Перетащите фото сюда</strong><span>или выберите JPEG или PNG</span>
              </button>}
            {busy === "Проверяем фото…" && <div className="scan-line" aria-hidden="true" />}
          </div>
          {image && <p className="file-name">{image.name}</p>}
          {result?.detection.model === "stage1" && <p className="hint">Демонстрационная модель, обученная на открытых данных.</p>}
        </section>
        <section className="panel invoice-panel">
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
          {error && <p className="hint error" role="alert">{error}</p>}
        </section>
      </form>
      {result && <div className="result-layout">
        <div className="panel result-panel">
          <Comparison rows={result.rows} focusedClass={focusedClass} onFocus={focusReview} />
          <button className="button primary save" disabled={!!busy} onClick={save}>Сохранить в историю</button>
        </div>
        <BatchPassport counts={result.detection.counts} />
      </div>}
    </>
  );
}
