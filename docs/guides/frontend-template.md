# Frontend Template

Use `viewer/static/rpent-ui.css` as the default base for repository viewers.
It is adapted from the Agent-as-Policy Viewer.

## Base Layout

```html
<link rel="stylesheet" href="/static/rpent-ui.css">
<link rel="stylesheet" href="/static/my-viewer.css">

<body class="rp-app">
  <nav class="rp-topbar">
    <a href="/">RPent</a>
    <span>Viewer name</span>
    <span>RUN ID</span>
  </nav>
  <main class="rp-shell">...</main>
</body>
```

Use `.rp-label` for technical labels, `.rp-badge` for state, and `.rp-shell` for
the 1120-pixel content column. Add `.success` or `.failure` to badges when needed.

## Rules

- Keep the canvas white and the top bar black.
- Use thin gray borders and compact rows.
- Use the sans font for content and the mono font for IDs, paths, and states.
- Write short labels. Put details in expandable panels.
- Keep experiment-specific layout in a separate stylesheet.
- Do not add gradients, decorative textures, oversized headings, or remote assets.
