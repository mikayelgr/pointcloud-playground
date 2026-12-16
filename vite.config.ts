import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";
import { FILE_EXTS, prose, RUN_FAMILIES, RUN_IDS } from "./src/data/site";

/** The public address of the site, in one place: canonical link, Open Graph / Twitter / JSON-LD URLs, robots.txt and
 * sitemap.xml all come from it. Override with VITE_SITE_URL (environment variable or .env file) for another domain. */
const DEFAULT_SITE_URL = "https://pointcloud-playground.vercel.app";

/** Fills the placeholders in index.html (`%SITE_URL%`, and facts derived from the app's own data, so the description,
 * structured data and no-JavaScript text never go stale: `%RUN_COUNT%`, `%FAMILIES%`, `%FAMILIES_PROSE%`,
 * `%FILE_TYPES%`), and writes robots.txt and sitemap.xml next to it in the build. The app uses hash routes
 * (#/segment…), which search engines treat as one page, so the sitemap lists only the root. */
function site(url: string): Plugin {
  const fill: Record<string, string> = {
    "%SITE_URL%": url,
    "%RUN_COUNT%": String(RUN_IDS.length),
    "%FAMILIES%": RUN_FAMILIES.join(", "),
    "%FAMILIES_PROSE%": prose(RUN_FAMILIES),
    "%FILE_TYPES%": prose(FILE_EXTS.map((e) => "." + e)),
  };
  return {
    name: "site-url",
    transformIndexHtml: {
      order: "pre",
      handler: (html) => {
        const out = Object.entries(fill).reduce((h, [k, v]) => h.replaceAll(k, v), html);
        const left = out.match(/%[A-Z_]+%/);
        if (left) throw new Error(`index.html: no value for the placeholder ${left[0]}`);
        return out;
      },
    },
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "robots.txt", source: `User-agent: *\nAllow: /\n\nSitemap: ${url}/sitemap.xml\n` });
      this.emitFile({
        type: "asset", fileName: "sitemap.xml",
        source: `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n`
          + `  <url><loc>${url}/</loc><lastmod>${new Date().toISOString().slice(0, 10)}</lastmod></url>\n</urlset>\n`,
      });
    },
  };
}

// The Python sources in py/ are bundled into the compute worker as text (`?raw` imports), so a build is self-contained.
export default defineConfig(({ mode }) => {
  const siteUrl = (loadEnv(mode, ".", "VITE_").VITE_SITE_URL || DEFAULT_SITE_URL).replace(/\/+$/, "");
  return {
    plugins: [react(), site(siteUrl)],
    worker: { format: "es" },
    server: { port: 5173 },
  };
});
