# Pl@ntDINO project page

Static site for GitHub Pages: one `index.html` plus images and fonts. No build step and no external requests (fonts are self-hosted).

```
index.html                 the page (HTML, CSS and JS in one file)
.nojekyll                  tells GitHub Pages to serve files as-is
static/favicon.svg
static/fonts/              Schibsted Grotesk, Source Serif 4, JetBrains Mono (SIL OFL, licences included)
static/images/             paper figures as WebP, og.jpg for link previews
static/images/plot/        hero slider: plot photo + PCA maps of six backbones
```

## Deploy

**Option A, `docs/` folder in the code repo** (gives `https://ilyassmoummad.github.io/plantdino/`):

1. Copy everything here, including `.nojekyll`, into `docs/` in `ilyassmoummad/plantdino`.
2. On GitHub: Settings > Pages > Build and deployment > Deploy from a branch > `main` / `/docs`.

**Option B, `gh-pages` branch:** put these files at the root of a `gh-pages` branch and select that branch in Settings > Pages.

All paths are relative, so the page works from any sub-path.

## Preview locally

```
python3 -m http.server 8000
```

then open http://localhost:8000.

## Before publishing

- `og:image` in the `<head>` uses an absolute URL that assumes `https://ilyassmoummad.github.io/plantdino/`. Change it if the site lives elsewhere.
- Check the loading snippet in the "Use it" section against the Hugging Face model card.
- The BibTeX entry matches the Hugging Face model card; update both once the paper has a venue.

## Editing content

Most numbers are data arrays in the `<script>` at the end of `index.html`:

| What | Where |
|---|---|
| Results-at-a-glance dot plots | `panels` |
| Findings bar charts and text | `finds` |
| Benchmark and model tables | `ds`, `mt` |
| Full results tables | the `table('tSpecies', ...)` calls |
| Hero slider models and captions | `maps` |

In the results tables, bold (best) and underline (second best) among self-supervised models are computed automatically. Lower-is-better columns are listed in the `lower` option.
