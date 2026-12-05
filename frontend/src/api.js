// Выполняет HTTP-запросы к FastAPI и приводит ошибки к общему формату.
// Файлы отправляются через FormData, JSON — через обычный fetch.
export async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const message = typeof data?.detail === "string" ? data.detail : "Не удалось выполнить запрос к серверу";
    throw new Error(message);
  }
  return data;
}

export function postJson(path, data) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export function postImage(path, image, fields = {}) {
  const body = new FormData();
  body.append("image", image);
  for (const [name, value] of Object.entries(fields)) body.append(name, value);
  return request(path, { method: "POST", body });
}
