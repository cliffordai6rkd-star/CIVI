# CIVI

Project website for **Contact-Informed Visuomotor Interface: Learning Force–Vision Fusion in Image Space for Contact-Rich Manipulation**.

Website: https://cliffordai6rkd-star.github.io/CIVI/

This `gh-pages` branch contains the static project website. The research code lives on the repository’s other branches.

## Preview locally

Open `index.html` in a browser, or run:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Then visit http://127.0.0.1:8765.

## Update content

- `index.html`: project text, real-world result table, and paper links.
- `static/js/content.js`: K4 results, comparison charts, and video paths.
- `static/css/index.css`: layout and styling.
- `static/images/civi/`: experiment images.
- `static/pdfs/civi-draft.pdf`: the current paper draft.

The four tasks are Wipe Board, Peel Cucumber, LIBERO-FT K4, and ForceBench Weight Sort. Results are preliminary; Weight Sort results and demo videos are pending.

To add videos, copy browser-compatible MP4 files into `static/videos/` and fill the corresponding `videos` paths in `static/js/content.js`. Empty paths keep the placeholder covers.

## Publish updates

GitHub Pages publishes the root of the `gh-pages` branch. After editing and previewing the site:

```bash
git add .
git commit -m "Update CIVI project website"
git push origin gh-pages
```

Deployment status appears under the repository’s **Actions** and **Settings → Pages**.

## Sources and credits

K4 results follow the author-provided table received on December 2, 2026. Real-world results follow Table 1 of the supplied draft, restricted to the two selected tasks. The K4 visualization shows recorded renderer output; the Weight Sort cover is a training scene, not an evaluation result.

Started from the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template), adapted from [Nerfies](https://nerfies.github.io/). Template attribution and its [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license are retained. Paper and experiment media belong to their respective rights holders.
