import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Relative base so the built dashboard works from any folder, including inside the portfolio site.
export default defineConfig({
  base: "./",
  plugins: [react()],
});
