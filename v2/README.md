# CIVI project page · v2 draft

[Open the page](https://cliffordai6rkd-star.github.io/CIVI/v2/) · [Paper](https://arxiv.org/abs/2612.13510v2) · [Research code](https://github.com/cliffordai6rkd-star/CIVI/tree/main)

This directory is a self-contained English-language draft. It shares the GitHub Pages deployment with the older homepage. Publishing changes to this directory leaves the root page in place. The draft asks search engines not to index it. Anyone with its URL can still read it.

## Preview

From this directory run `python3 -m http.server 8765 --bind 127.0.0.1`, then open [the local page](http://127.0.0.1:8765/). No build, API keys, third-party scripts or analytics are required.

## Source notes

- The authors, results and citations follow [arXiv v2](https://arxiv.org/html/2612.13510v2) and [main at 253b783](https://github.com/cliffordai6rkd-star/CIVI/tree/253b7832d2ca3a5746ff66770bfca700e5828c41).
- The LIBERO-FT K4 renderer snapshots come from [the original project page](https://github.com/cliffordai6rkd-star/CIVI/tree/9e7e0b7117af6f246de7d3e9e77146b93e8c5a54/static/images/civi). The spatial mask shown here is specific to that renderer.
- The architecture, real trial sequences and simulation pairs are unmodified Figures 3, 4 and 5 in `assets/`. The views use CSS crops. Figure 4 compares separate rollouts, while Figure 5 pairs the same frame. If replacing figures, update the pixel coordinates in `style.css` and `page.js`.
- The task charts read counts from the real-world table in `index.html`. The reported percentage-point changes use unrounded trial counts.
- Before promoting this draft to a different path, review the indexing directive and the absolute Open Graph image URL.

Local font subsets are Inter and DM Mono, distributed with the [Inter license](assets/OFL.txt) and [DM Mono license](assets/DM-Mono-OFL.txt). The original site credits remain in the footer. Research figures and recorded images belong to their respective authors.
