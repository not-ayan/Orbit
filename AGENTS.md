# ORBIT Project Agent Instructions & Active Skills Policy

## Required Skills Activation

Whenever handling tasks in this repository, always inspect and leverage the relevant specialized skills from `.agents/skills/`:

### 1. Design & Architecture Skills
- **`frontend-design`** (`.agents/skills/frontend-design/SKILL.md`):
  - Mandatory for all frontend, visualization, UI components, HTML widgets, dashboards, or presentation design.
  - Make deliberate, opinionated choices for palettes, typography, and visual hierarchy.
  - Strictly avoid generic AI template tropes (e.g. indiscriminate card grids, arbitrary accenting, generic SaaS chrome).
- **`web-design-guidelines`** (`.agents/skills/web-design-guidelines/SKILL.md`):
  - Mandatory for auditing and reviewing user interfaces, accessibility, keyboard navigation, and WCAG compliance.
- **`codebase-design`** (`.agents/skills/codebase-design/SKILL.md`):
  - Mandatory when designing module interfaces, class hierarchies, or refactoring code architecture.
  - Emphasize deep modules (simple interface, powerful implementation), information hiding, and testability.

### 2. Research & Investigation Skills
- **`research`** (`.agents/skills/research/SKILL.md`):
  - Mandatory when investigating technical questions, literature facts, API specifications, or experimental baselines.
  - Always trace claims back to high-trust primary sources (first-party code, official documentation, peer-reviewed papers).
  - Document findings with rigorous citations in project documentation.
- **`mle-workflow`** (`.agents/skills/mle-workflow/SKILL.md`):
  - Mandatory for all machine learning pipeline modifications, data contracts, training runs, and benchmark evaluations.
- **`pytorch-patterns`** (`.agents/skills/pytorch-patterns/SKILL.md`):
  - Mandatory for PyTorch model design, training loop optimization, numerical stability, and parameter freezing/adaptation.

