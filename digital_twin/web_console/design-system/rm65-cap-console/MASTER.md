# Design System: RM65 Cap Console

Generated via `ui-ux-pro-max` (`density: 8/10`, `Minimalism & Swiss Style`, Dark Industrial Robotics Telemetry).

## Design Dials
- **Density:** 8/10 — Dense / Industrial Control Dashboard
- **Pattern:** App Shell (Top Safety Bar + Dual-Camera Telemetry Workspace + Action Control Dock)
- **Style:** Minimalism & Swiss Style (crisp 1px borders, high-contrast neutral surfaces, tabular figures, semantic status badges)

## Semantic Color Tokens
| Role | Hex | CSS Variable |
|---|---|---|
| Background | `#020617` | `--color-background` |
| Primary Surface | `#0F172A` | `--color-primary` |
| Card Surface | `#0E1223` | `--color-card` |
| Secondary / Input | `#1E293B` | `--color-secondary` |
| Muted Surface | `#1A1E2F` | `--color-muted` |
| Foreground | `#F8FAFC` | `--color-foreground` |
| Muted Foreground | `#94A3B8` | `--color-muted-foreground` |
| Border | `#334155` | `--color-border` |
| Accent / Active CTA | `#22C55E` | `--color-accent` |
| On Accent | `#0F172A` | `--color-on-accent` |
| Destructive / E-STOP | `#EF4444` | `--color-destructive` |
| Focus Ring | `#FFFFFF` | `--color-ring` |

## Typography
- **Heading & Telemetry:** `Fira Code`, `Cascadia Code`, `Consolas`, monospace (`font-variant-numeric: tabular-nums`)
- **UI Body:** `Fira Sans`, `Segoe UI`, `Microsoft YaHei UI`, sans-serif

## Accessibility & Safety Rules
- Minimum contrast >= 4.5:1 for normal text on dark surfaces (`#F8FAFC` on `#0E1223` > 16:1; `#94A3B8` on `#0E1223` > 6.5:1)
- Minimum 44x44px hit targets on all primary/jog/E-STOP buttons
- Visible 2px `#FFFFFF` focus ring on `:focus-visible`
- Pure inline SVG icons (zero emoji icons)
- `prefers-reduced-motion` supported
- Keyboard shortcuts automatically suppressed when typing in inputs or modals
