# Campus Intros: design system ("Frosted light")

Minimal, glassy, editorial, and mostly white. The pages read like a well-set magazine printed on frosted white glass: big serif headlines, quiet grotesk text, lots of air, and white translucent panels over a near-white wash that is barely tinted.

## Principles

1. **One wash, many panes.** A single fixed colour wash (periwinkle, blush, mint) sits behind every page. Content lives on frosted panes above it. The wash is what makes the glass read as glass; never put glass on a flat background.
2. **Type does the hierarchy.** Headlines are large Bodoni Moda; everything else is Hanken Grotesk. Weight and size carry emphasis, not colour.
3. **Ink first, accent rarely.** Text and primary buttons are ink. The electric indigo accent marks the one thing to look at: a focus ring, the active data series, a link.
4. **Numbers are set like a magazine table:** tabular figures, generous row height, hairline rules only between rows.
5. **Honest labels stay visible.** Every simulated number keeps its "simulated" label; the design never hides it.

## Tokens

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#f6f7f9` | `#0b0c10` | page base under the wash |
| `--wash-1/2/3` | `#e4e9f4` `#f1e9ee` `#e6f0ec` | `#232838` `#2e2430` `#1d2a27` | the colour wash behind the glass |
| `--glass` | `rgba(255,255,255,.62)` | `rgba(28,30,38,.55)` | panes |
| `--glass-strong` | `rgba(255,255,255,.82)` | `rgba(24,26,34,.82)` | sheets, toasts, buttons, inputs |
| `--glass-line` | `rgba(255,255,255,.75)` | `rgba(255,255,255,.09)` | pane edge highlight |
| `--line` | `rgba(16,17,20,.10)` | `rgba(255,255,255,.10)` | hairlines between rows |
| `--ink` / `--ink-2` / `--ink-3` | `#101114` `#454a57` `#646a7a` | `#f2f3f6` `#b9bdc9` `#8f94a3` | text, secondary, captions |
| `--accent` | `#3b30ff` | `#8b85ff` | the single highlight colour |
| `--good` / `--warn` / `--bad` | `#0f7a4f` `#8a4b00` `#b42318` | `#6fd3a5` `#f0b25a` `#ff8b80` | status only, always with a label |
| `--blur` | `blur(28px) saturate(1.8)` | same | backdrop filter for panes |
| `--sheen` | white top-to-clear gradient | faint | the light catching the top of each pane |
| `--shadow` / `--shadow-lift` | inset top highlight, 1px edge, three soft drops | darker | resting and hovered panes |
| `--radius` / `--radius-s` | `20px` / `12px` | | panes / controls inside panes |

## Type

- **Display:** Bodoni Moda (Google Fonts), 500 weight, tracking −0.02em, italic for the one word that matters in a headline.
- **Text:** Hanken Grotesk 400/500/600.
- Scale: 4.5rem hero (desktop), 2.6rem page title, 1.6rem section, 1.15rem pane title, 1rem body, 0.85rem caption.

## Components

- **Pane** (`.panel`): white glass, 1px glass-line border, a top sheen, an inset highlight and layered soft shadows, 20px radius. On hover (mouse only) it lifts and a soft light follows the pointer.
- **Buttons:** pill. Primary = ink fill; secondary = glass with hairline; quiet = text only.
- **Chips:** glass pills; pressed = ink fill.
- **Tabs:** a glass capsule; the current page is an ink pill.
- **Charts:** fixed categorical order from the validated palette, direct labels, tabular numerals.

## Motion

- One entrance per screen: a rise with a small blur clearing.
- Sections on the Lab and Evaluation pages reveal once as they scroll in (`web/glass.js`). Content is never left hidden: everything shows after 6 s, on print, and without JavaScript.
- Panes lift on hover, with a pointer-following light.
- A progress bar shows for slow requests.
- A faint grain sits over everything so the frost reads as a material.
- All motion stops under `prefers-reduced-motion`.
