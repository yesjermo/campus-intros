# Campus Intros: design system ("Frosted light")

Minimal, glassy, editorial. The pages read like a well-set magazine printed on frosted glass: big serif headlines, quiet grotesk text, lots of air, and translucent panels floating over a soft colour wash.

## Principles

1. **One wash, many panes.** A single fixed colour wash (periwinkle, blush, mint) sits behind every page. Content lives on frosted panes above it. The wash is what makes the glass read as glass; never put glass on a flat background.
2. **Type does the hierarchy.** Headlines are large Bodoni Moda; everything else is Hanken Grotesk. Weight and size carry emphasis, not colour.
3. **Ink first, accent rarely.** Text and primary buttons are ink. The electric indigo accent marks the one thing to look at: a focus ring, the active data series, a link.
4. **Numbers are set like a magazine table:** tabular figures, generous row height, hairline rules only between rows.
5. **Honest labels stay visible.** Every simulated number keeps its "simulated" label; the design never hides it.

## Tokens

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#eef1f6` | `#0b0c10` | page base under the wash |
| `--wash-1/2/3` | `#c9d3ff` `#ffd6e0` `#cdeee2` | `#2a2f6b` `#5b2a45` `#1f4a3e` | the colour wash behind the glass |
| `--glass` | `rgba(255,255,255,.58)` | `rgba(24,26,34,.56)` | panes |
| `--glass-strong` | `rgba(255,255,255,.82)` | `rgba(24,26,34,.82)` | sheets, toasts, buttons, inputs |
| `--glass-line` | `rgba(255,255,255,.75)` | `rgba(255,255,255,.09)` | pane edge highlight |
| `--line` | `rgba(16,17,20,.10)` | `rgba(255,255,255,.10)` | hairlines between rows |
| `--ink` / `--ink-2` / `--ink-3` | `#101114` `#454a57` `#646a7a` | `#f2f3f6` `#b9bdc9` `#8f94a3` | text, secondary, captions |
| `--accent` | `#3b30ff` | `#8b85ff` | the single highlight colour |
| `--good` / `--warn` / `--bad` | `#0f7a4f` `#8a4b00` `#b42318` | `#6fd3a5` `#f0b25a` `#ff8b80` | status only, always with a label |
| `--blur` | `blur(22px) saturate(1.6)` | same | backdrop filter for panes |
| `--radius` / `--radius-s` | `16px` / `10px` | | panes / controls inside panes |

## Type

- **Display:** Bodoni Moda (Google Fonts), 500 weight, tracking −0.02em, italic for the one word that matters in a headline.
- **Text:** Hanken Grotesk 400/500/600.
- Scale: 4.5rem hero (desktop), 2.6rem page title, 1.6rem section, 1.15rem pane title, 1rem body, 0.85rem caption.

## Components

- **Pane** (`.panel`): glass, 1px glass-line border, soft shadow, 16px radius.
- **Buttons:** pill. Primary = ink fill; secondary = glass with hairline; quiet = text only.
- **Chips:** glass pills; pressed = ink fill.
- **Tabs:** a glass capsule; the current page is an ink pill.
- **Charts:** fixed categorical order from the validated palette, direct labels, tabular numerals.

## Motion

One entrance per screen (a 450 ms rise with a 2 px blur clearing), a progress bar for slow requests, and nothing else. All motion stops under `prefers-reduced-motion`.
