// Показывает фото и рамки в координатах исходного изображения.
// Пропорциональное позиционирование сохраняется при изменении ширины окна.
import { SINGULAR } from "./fruit";

export default function Photo({ url, detection, focusedClass, showLabels = true }) {
  return (
    <figure className="photo">
      <img src={url} alt="Фото поставки фруктов" />
      {detection?.boxes.map(({ class_name, confidence, box, uncertain }, i) => {
        const [x1, y1, x2, y2] = box;
        const percent = (value, dimension) => `${100 * value / dimension}%`;
        const caption = `${SINGULAR[class_name]} ${Math.round(confidence * 100)}%`;
        const emphasized = uncertain && class_name === focusedClass;
        const reviewStyle = focusedClass ? emphasized ? "box-emphasis" : "box-muted" : "";
        return (
          <span key={i} className={`box ${uncertain ? "uncertain" : ""} ${reviewStyle}`}
            style={{ left: percent(x1, detection.width), top: percent(y1, detection.height),
              width: percent(x2 - x1, detection.width), height: percent(y2 - y1, detection.height) }}
            aria-label={uncertain ? `Сомнительная рамка: ${caption}` : caption}>
            {showLabels && <span className="box-label" title={caption}>{caption}</span>}
          </span>
        );
      })}
    </figure>
  );
}
