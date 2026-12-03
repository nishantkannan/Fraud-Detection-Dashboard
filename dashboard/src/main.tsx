import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { Cover } from "./Cover";
import "./styles.css";

const root = document.documentElement;
const setTheme = (theme: unknown) => {
  if (theme === "dark" || theme === "light") root.dataset.theme = theme;
};

// A page that embeds the dashboard can set its theme (?theme=dark|light, or a
// {type: "theme", theme} message) so the two match.
setTheme(new URLSearchParams(location.search).get("theme"));

if (window.parent !== window) {
  // Report the content height so the embedding page can size the frame and avoid a
  // second scrollbar. The parent may start listening after the first report, so every
  // message from it is answered with the current height too.
  const report = () =>
    window.parent.postMessage({ type: "fraud-dashboard:height", height: Math.ceil(document.body.getBoundingClientRect().height) }, "*");
  new ResizeObserver(report).observe(document.body);
  window.addEventListener("message", (e) => {
    if (e.source !== window.parent) return;
    if (e.data?.type === "theme") setTheme(e.data.theme);
    report();
  });
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {new URLSearchParams(location.search).has("cover") ? <Cover /> : <App />}
  </StrictMode>,
);
