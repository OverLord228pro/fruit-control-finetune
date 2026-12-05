// Запускает React и переключает приёмку, историю и выбранную сцену.
// Все страницы используют API с общего адреса Vite.
import { useState } from "react";
import { createRoot } from "react-dom/client";
import { History, Scene } from "./History";
import Workspace from "./Workspace";
import "./styles.css";
import "./layout.css";

function App() {
  const [view, setView] = useState("new");
  const [scene, setScene] = useState(null);

  function openScene(id) {
    setScene(id);
    setView("scene");
  }

  return (
    <>
      <header className="appbar">
        <div className="appbar-inner">
          <span className="brand"><span className="fruit-mark" aria-hidden="true" />Фруктовый контроль</span>
          <nav aria-label="Разделы">
            <button type="button" aria-current={view === "new" ? "page" : undefined}
              onClick={() => setView("new")}>Приёмка</button>
            <button type="button" aria-current={view !== "new" ? "page" : undefined}
              onClick={() => setView("history")}>История</button>
          </nav>
        </div>
      </header>
      <main>
        {view === "new" && <Workspace openScene={openScene} />}
        {view === "history" && <History openScene={openScene} />}
        {view === "scene" && <Scene key={scene} id={scene} back={() => setView("history")} />}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")).render(<App />);
