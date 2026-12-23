# Documentation style guide

Not built into the site. Every page under `docs/src` follows it. Pages are MyST Markdown; the
extensions on are `colon_fence`, `deflist`, `dollarmath`, `amsmath` and `attrs_inline`, plus
`sphinx-design` (cards, tabs, dropdowns), `sphinxcontrib-mermaid` and `sphinx-gallery`.

## Page template

1. Assume the reader knows crystallography and is new to formfactory. Open with the task,
   a scientific question or a result. Skip announcements of what the page covers.
2. Put the first useful command near the top. Explain choices and how to recognise success.
   A familiar command rarely needs a paraphrase.
3. Give each paragraph one job. Let a short answer stand on its own.
4. Alternatives (ShelXle / SHELXL / Olex2, X-ray / electron, CLI / Python) go in tabs.
5. Details and long option lists go in dropdowns. Requirements and caveats that change what the
   reader should do go in a `warning` or `note`, at most two per page.
6. Tables for anything tabular, Mermaid for a flow that would take a paragraph.
7. Math in `$...$` and `$$...$$`, labelled when cross-referenced. Define the symbols right after the
   equation and take the conventions from the code.
8. One home per fact. Link with `{doc}` or `{ref}` instead of repeating.
9. Pages end with their last section; the theme links to the previous and next page.

## Wording

- Headings are in sentence case ("Updating until the refinement converges"). Proper names and
  program names keep their capitals (SHELXL, Olex2, Hirshfeld).
- The pages describe what the package does now; its history is in the changelog.
- The model is "the density model". Its name `pet-rho-omol-l` appears only where a setting or a
  file name needs it (`model = "pet-rho-omol-l"`, `pet-rho-omol-nospin-l-v1.0.0.ckpt`).
- A term of the package or of a program is defined in the sentence that first uses it on a page
  (a "click" is one press of the refine button of ShelXle).
- Use math for symbols such as $F_o - F_c$, $R_1$ and $F_o^2$. Use a minus sign
  for negative numbers (−10 to +10) and a space before units (7 GiB, 0.85 Å$^{-1}$).
- Name the person or program responsible for the action. “SHELXL reads the correction
  from `NAME.fab`” is natural. A file contains values, a flag selects an option and a
  researcher interprets the results. Avoid giving files, settings or loops intentions.
- State the observation directly. “The refined thickness is 419 Å” is clearer than
  “The thickness has moved to 419 Å”. Give the starting value when the change matters.
- In tutorials, explain how a result informs the next step. Use “we” for choices
  made in the experiment. Save questions for the scientific point of the exercise.
- Explain the purpose of a command and how to recognise success. Skip narration of
  routine output. In a long log, quote only the lines needed for the next decision.
- Keep definitions, conditions and consequences in separate sentences when combining
  them would obscure the reasoning.

The README, the installation page, the quickstart, the tutorials and the guides are written in full
sentences for a reader who has not used the package, and say why a step is there. The reference,
formulation and developer pages stay compact.

## Syntax

- Shell blocks use the `console` language with a `$ ` prompt; output follows without a prompt.
  Python blocks use `python`.
- `{py:func}` and `{py:class}` name only the objects of `formfactory.__all__`; other names, files
  and options go in backticks.
- Link pages with `{doc}`, by a path from the source root (`{doc}`/guides/shelxle``) or relative
  to the page.
- A label in parentheses after the closing `$$` numbers an equation, and `{eq}` references it. For
  aligned lines, use an `amsmath` environment directly, without `$$`.
- Tabs: one `tab-set` per alternative, with `:sync-group:` and `:sync:` to keep several sets in
  step. Dropdowns: `:::{dropdown} Title`, with `:open:` to start expanded. A custom admonition
  title takes `{admonition}` with a `:class:`.
- The `sphinx-design` and Mermaid syntax is in their documentation; the existing pages show each
  directive in use.

## Examples

Gallery examples live in `docs/examples/plot_*.py` (sphinx-gallery: `# %%` cells, the first
docstring is the title). They use the bundled L-alanine data (`formfactory.example_data("alanine")`)
and the density model, downloaded on first use. Each runs on a CPU in under a minute once
the model is cached. Keep the setup brief. Explain what to look for in the figures and why
it matters. The pages in `docs/src/examples` are generated;
do not edit or commit them.

## Building and checking

```console
$ sphinx-build -W -n --keep-going docs/src docs/build/html
$ python tools/screens.py docs/build/html OUT_DIR index guides/shelxle
```
