# Steam Indie Launch Advisor | SWE402 Task 1

Compile main.tex from the folder that contains it. The text, equations, tables,
contents, retrieval steps and agent steps are editable LaTeX. The graphs,
architecture diagram and demonstration frames are local PNG files.

## Build

- Tectonic: run tectonic main.tex
- TeX Live or MiKTeX: run xelatex -interaction=nonstopmode -halt-on-error main.tex twice.
- Overleaf: upload this ZIP as a new project, choose XeLaTeX and open main.tex.

The first run may fetch standard TeX packages. No application server, private
credentials, dataset or Python environment is needed. The resulting main.pdf
is the report. Keep figures/ and sections/ alongside main.tex.

## Editing

Each sections/page-NN.tex file holds one page. The reportpage environment
keeps the layout on 29 pages. When adding substantial material, recheck the
page fit, the numbered captions and the page references in page-02.tex.
The screenshot sources are the submitted demonstration, recorded on release
1.2.0. The submitted code is revision c7ba99f with frontend 1.2.1.


## Print edition

The body uses 12 pt Times New Roman with 18 pt baseline spacing, black headings
and grayscale tables. Charts and application screenshots retain their original
colours. Captions, tables and references use smaller sizes.

The submitted PDF embeds Times New Roman. Use XeLaTeX with Times New Roman
installed, or place your own licensed times.ttf, timesbd.ttf, timesi.ttf and
timesbi.ttf in the main.tex directory. If the font is unavailable the project
uses TeX Gyre Termes. Font substitutions may change line breaks. Check the
PAGEHEIGHT entries in main.log against the available text height before export.
Font files are not included in the ZIP.
