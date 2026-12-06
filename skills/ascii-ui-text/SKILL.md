---
name: ascii-ui-text
description: >-
  MANDATORY before writing or editing any string a user sees in any T1DM project: Compose `Text`,
  string resources, notifications, widgets, QML labels, car head-unit drawing text. Every such
  string is ASCII only. The one exception is the BG direction arrow.
  Triggers: "add a label",
  "dash", "bullet", "ellipsis", "arrow", "icon glyph", "emoji", "symbol", "unicode".
---

# ASCII-only UI text

Every user-visible string uses printable ASCII (`0x20`-`0x7E`). No emoji, no typographic
punctuation, no symbol glyphs, no invisible spacing characters.

| Not this | This |
| --- | --- |
| `—` `–` | `-` |
| `…` | `...` |
| `·` `•` | `,` `/` or `-` |
| `×` `≥` `≤` `≈` | `x` `>=` `<=` `~` |
| `✕` `✓` | an icon with a `contentDescription` |
| `'` `'` `"` `"` | `'` `"` |
| U+2007 figure space, U+00A0 | pad with a normal space or lay out in the UI |

Applies to string literals, string resources, `\uXXXX` escapes and `Char(0x...)` built text. Does
not apply to comments, KDoc, docs or logs.

## Exception: the BG direction arrow

The trend glyphs are Unicode, because ASCII stand-ins (`^^ / -> \ vv`) do not read as directions:

| Trend | Glyph |
| --- | --- |
| rising fast | `⇈` |
| rising | `↗` |
| flat | `→` |
| falling | `↘` |
| falling fast | `⇊` |

- The set is defined once, in T1DMDROID `BgFormat.arrow`. Call it; do not redraw the arrow.
- A watch-link consumer (T1DMKDE, T1DMAUTO) draws the same set from the trend enum it receives.

## Exception: letters of a translation

A translated string resource (`values-<lang>/strings.xml`) may use the letters of its language:
`ä ö ü ß` (de), `é è ê ë à â î ï ô û ù ç œ æ` with their capitals (fr), `ç ğ ı İ ş ö ü` with their
capitals (tr), and the language's own name in the language picker. Punctuation, symbols and
spacing stay ASCII, as in the table above. Kotlin literals and the default `values/` stay ASCII.

Nothing else is exempt. A new exception is an edit to this file.

## Check

```
grep -rnP '"[^"\n]*[^\x00-\x7F][^"\n]*"' --include=*.kt --include=*.qml .
grep -rnE 'Char\(0x[0-9A-Fa-f]{2,4}\)|\\u[0-9A-Fa-f]{4}' --include=*.kt .
```

Only the arrow set may appear in a hit outside a comment.
