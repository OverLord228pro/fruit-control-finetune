// Названия четырёх классов для русскоязычного интерфейса.
// Латинские ключи совпадают с API и порядком классов YOLO.
export const FRUITS = { apple: "Яблоки", banana: "Бананы", pear: "Груши", orange: "Апельсины" };
export const SINGULAR = { apple: "Яблоко", banana: "Банан", pear: "Груша", orange: "Апельсин" };
export const EMPTY_INVOICE = { apple: "", banana: "", pear: "", orange: "" };

export function dateLabel(iso) {
  return new Intl.DateTimeFormat("ru-RU", { dateStyle: "medium", timeStyle: "short" }).format(new Date(iso));
}
