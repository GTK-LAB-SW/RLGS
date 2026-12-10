# RLGS Project Page

This branch contains the [RLGS project website](https://gtk-lab-sw.github.io/RLGS/). Research code and reproduction instructions are available on the [`main` branch](https://github.com/GTK-LAB-SW/RLGS/tree/main).

## Local Preview

No build step is required. Open `index.html` directly, or run the following command from the branch root:

```bash
python3 -m http.server 4174 --bind 127.0.0.1
```

Then open [http://127.0.0.1:4174/](http://127.0.0.1:4174/).

## Deployment

Pushes to `project-page` trigger the [GitHub Pages workflow](.github/workflows/pages.yml), which publishes `index.html`, `styles.css`, `script.js`, and `assets/`.
