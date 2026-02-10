# Icon replacements (Lucide / Phosphor)

Use these names when replacing emoji or Unicode symbols with **Lucide** or **Phosphor** icons for a clean Photoshop-like toolbar.

## Toolbar (left panel)

| Current   | Action           | **Lucide**     | **Phosphor**   |
|----------|------------------|----------------|----------------|
| ✋       | View / Hand      | `hand`         | `hand`         |
| ↖️       | Edit / Select    | `mouse-pointer` or `move` | `cursor` or `arrow-square-out` |
| ➕       | Create bubble    | `square-plus` or `box-select` | `plus-square` or `selection` |
| 🎯       | Sniper mode      | `crosshair` or `focus` | `target` or `crosshair` |
| ↩️       | Undo             | `undo`         | `arrow-counter-clockwise` |
| ↪️       | Redo             | `redo`         | `arrow-clockwise` |
| ⚙️       | Settings         | `settings`     | `gear`         |

## Top controls

| Current   | Action           | **Lucide**     | **Phosphor**   |
|----------|------------------|----------------|----------------|
| ◀ / ▶    | Prev/Next page   | `chevron-left` / `chevron-right` | `caret-left` / `caret-right` |
| 📷 Scan PS | Scan             | `scan` or `camera` | `scanner` or `camera` |
| 🧹 Clean Bugs | Clean          | `broom` or `trash-2` | `broom` or `trash` |
| 🎨 Detect Styles | Styles       | `palette` or `brush` | `palette` or `paint-brush` |
| 📝 Load Redakt | Load Redakt   | `file-text` or `book-open` | `file-text` or `book` |
| 🧩 Paste Redakt | Paste (AI)   | `clipboard-paste` or `sparkles` | `clipboard-text` or `magic-wand` |
| ❌ Clear | Clear             | `x` or `trash-2` | `x` or `trash` |
| 🚀 Export to PS | Export       | `upload` or `send` | `export` or `upload-simple` |

## Redakt panel

| Current   | Action           | **Lucide**     | **Phosphor**   |
|----------|------------------|----------------|----------------|
| ▶ / ◀    | Toggle panel     | `chevron-right` / `chevron-left` | `caret-right` / `caret-left` |

## Integration notes

- **Lucide**: `pip install lucide-python` or use SVG/PNG from [lucide.dev](https://lucide.dev).
- **Phosphor**: use SVG from [phosphoricons.com](https://phosphoricons.com) or `phosphor-icons` package.
- In PyQt6, set icon with `QIcon("path/to/icon.svg")` or `QIcon.fromTheme("name")` if using a theme.
- Prefer **outline** (stroke) style and **24px** size for toolbar; **20px** for top bar buttons.
