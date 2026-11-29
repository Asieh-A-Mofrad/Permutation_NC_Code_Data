# Numerical Figures

From the repository root, install `requirements-plots.txt` and run:

```sh
python figures/editable/generate_result_figures.py
python figures/editable/generate_schedule_figures.py
python figures/editable/generate_validation_figures.py
```

The generators read the archived exports under `validation/`. They do not run
new recall experiments or require the private manuscript repository. Outputs
are PDFs and PNGs in `figures/` and editable SVGs in this directory. These
generated files are ignored by Git and can be recreated locally.

The plotting dependencies are Matplotlib 3.9.4 and NumPy 2.0.2. Arial is the
manuscript font; Matplotlib substitutes an available font if it is absent.
Font availability and renderer versions can affect typography without changing
the measurements. The conceptual schematics are maintained with the manuscript,
not in this numerical reproduction package.
