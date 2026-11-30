# Campus Intros: design system ("Frosted light")

Minimal, glassy, editorial, and mostly white. The pages read like a calm dating app set on frosted white glass: warm serif headlines and prompt answers, a friendly sans for everything you tap, lots of air, and white translucent panels over a near-white wash that is barely tinted.

## Principles

1. **One wash, many panes.** A single fixed colour wash (periwinkle, blush, mint) sits behind every page. Content lives on frosted panes above it. The wash is what makes the glass read as glass; never put glass on a flat background.
2. **Type does the hierarchy.** Headlines and prompt answers are Newsreader; the interface is DM Sans. Weight and size carry emphasis, not colour.
6. **Easy to touch.** Every control is at least 44px tall (primary buttons 48px), gives a small press response, and keeps a visible focus ring.
3. **Three colours: white, glass, black.** White is the page and its panels. Glass is the secondary colour: secondary buttons, chips, toggles and like buttons are translucent frosted glass. Black is the third: primary buttons, selected states, focus rings, links, the record button and progress. There is no brand hue; chart series keep their own palette so data stays readable.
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
| `--accent` | `#0e0f12` (black) | `#f2f3f6` | focus, links, selected and active marks |
| `--good` / `--warn` / `--bad` | `#0f7a4f` `#8a4b00` `#b42318` | `#6fd3a5` `#f0b25a` `#ff8b80` | status only, always with a label |
| `--blur` | `blur(28px) saturate(1.8)` | same | backdrop filter for panes |
| `--sheen` | white top-to-clear gradient | faint | the light catching the top of each pane |
| `--shadow` / `--shadow-lift` | inset top highlight, 1px edge, three soft drops | darker | resting and hovered panes |
| `--radius` / `--radius-s` | `16px` / `12px` | | panes / controls inside panes |

## Type

A Hinge-style pairing: a warm text serif for what people say, a clean sans for what they tap.

- **Display and prompts:** Newsreader (Google Fonts, optical sizes), 500 weight, tracking −0.015em. Italic for the one word that matters in a headline. Prompt answers are set large in roman.
- **Interface:** DM Sans 400/500/600 (optical sizes).
- Scale: 4.5rem hero (desktop), 2.6rem page title, 1.6rem section, 1.15rem pane title, 1rem body, 0.85rem caption.

## Components

- **Pane** (`.panel`): white glass with one edge treatment (an inset top highlight and a hairline shadow ring, no CSS border), a top sheen and layered soft shadows, 16px radius. On hover (mouse only) it lifts and a soft light follows the pointer.
- **Prompt card:** a glass-strong card inside the profile; the question in DM Sans, the answer large in Newsreader.
- **Glossy glass, two materials** (after Apple's Liquid Glass "regular" and "prominent" styles):
  - *Clear white glass* (`--g2-*`): secondary buttons, chips, toggles, prompt likes, icon buttons.
  - *Black glass* (`--g1-*`): primary buttons, selected chips and toggles, the current tab, the record button, toasts.
  - Both carry a specular highlight across the top, a bright top rim, a faint lower reflection and a soft drop shadow. On hover the gloss brightens; on press the control scales to 97%.
  - Dark mode swaps them: primary becomes white glass, secondary becomes smoky glass.
- **Buttons:** pill. Primary = black glass; secondary = clear white glass; quiet = text only.
- **Chips:** clear glass pills; pressed = black glass.
- **Tabs:** a glass capsule; the current page is an ink pill.
- **Charts:** fixed categorical order from the validated palette, direct labels, tabular numerals.

## Motion

- One entrance per screen: a short rise that starts already visible.
- Panes lift on hover, with a pointer-following light (`web/glass.js`, mouse and trackpad only).
- Buttons, chips and toggles scale down slightly when pressed.
- A progress bar shows for slow requests.
- All motion stops under `prefers-reduced-motion`.
