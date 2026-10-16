"""WCAG relative-luminance checks for the local learner interface."""

import re


def rgb(value):
    if value.startswith("#"):
        return [int(value[i : i + 2], 16) for i in (1, 3, 5)]
    return [float(n) for n in re.findall(r"[\d.]+", value)[:3]]


def luminance(value):
    channels = [n / 255 for n in rgb(value)]
    linear = [
        n / 12.92 if n <= 0.04045 else ((n + 0.055) / 1.055) ** 2.4 for n in channels
    ]
    return sum(n * w for n, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def contrast(foreground, background):
    high, low = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


TEXT_PAIRS = [
    ("ink", "bg"),
    ("ink", "surface"),
    ("muted", "bg"),
    ("muted", "surface"),
    ("placeholder", "surface"),
    ("accent", "bg"),
    ("accent", "accent-tint"),
    ("on-accent", "accent"),
    ("correct", "surface"),
    ("correct", "correct-tint"),
    ("incorrect", "surface"),
    ("incorrect", "incorrect-tint"),
    ("ink", "incorrect-tint"),
    ("warn", "surface"),
    ("warn", "warn-tint"),
    ("ink", "warn-tint"),
]
UI_PAIRS = [
    ("border", "surface"),
    ("border", "bg"),
    ("focus", "bg"),
    ("focus", "surface"),
    ("band", "surface"),
    ("ink", "band"),
]

# Read computed style, walking to the first opaque ancestor background. These
# components use opaque token backgrounds, so alpha compositing is unnecessary.
RENDERED = """() => {
  const selectors = '.btn:not(:disabled), .lead, .hint, .pending-note, .banner, .verdict, .feature, .compare dd, .skill-meta, .stat-label, .delta, .forecast, .tag, .instruction, .option-text';
  return [...document.querySelectorAll(selectors)].filter(el => el.getClientRects().length).map(el => {
    let bg = null;
    for (let n = el; n && !bg; n = n.parentElement) {
      const c = getComputedStyle(n).backgroundColor;
      if (c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent') bg = c;
    }
    return {selector: el.className, fg: getComputedStyle(el).color, bg: bg || 'rgb(255, 255, 255)'};
  });
}"""
