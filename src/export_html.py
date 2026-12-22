"""Exporte les notebooks en rapports HTML autonomes, avec sommaire, dans reports/.

Utilisation (depuis la racine du projet) : python src/export_html.py
Les notebooks ne sont ni modifiés ni réexécutés : on exporte leurs résultats enregistrés.
"""

import re
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "reports"

# Rapports dans l'ordre de lecture : notebook -> (partie, titre, description pour la page d'accueil).
REPORTS = {
    "TP_partie1": ("Partie 1", "Analyse de données de commentaires (Yelp)",
                   "Prétraitement, bag-of-words, TF-IDF, sélection de mots-clés, SVD et pipeline."),
    "TP_word2vec": ("Partie 1", "Plongement lexical Word2Vec",
                    "Word2Vec appris sur les avis, comparé à celui de Google."),
    "LSTM_w2v_Entraine": ("Partie 2", "LSTM sur Yelp avec notre Word2Vec",
                          "Prédire la note en lisant l'avis comme une séquence de mots."),
    "LSTM_w2v_Google": ("Partie 2", "LSTM sur Yelp avec les vecteurs Word2Vec de Google",
                        "Le même réseau avec des vecteurs pré-entraînés."),
    "LSTM_w2v_PubMed_multilabel": ("Partie 2", "Prédiction multi-label sur des abstracts médicaux (PubMed)",
                                   "Attribuer plusieurs catégories parmi 14 à un résumé."),
}

CSS = """
:root { --ink:#1f2933; --muted:#5f6b7a; --line:#dfe4ea; --accent:#2f5d8c; --soft:#f5f7fa; }
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
body { margin:0; color:var(--ink); background:#fff; font:16px/1.65 "Segoe UI",system-ui,-apple-system,sans-serif; }
a { color:var(--accent); }
.layout { display:grid; grid-template-columns:320px minmax(0,1fr); }
.toc { position:sticky; top:0; height:100vh; overflow-y:auto; padding:28px 20px 40px 24px; background:var(--soft);
       border-right:1px solid var(--line); font-size:14px; line-height:1.4; }
.toc h2 { margin:18px 0 8px; font-size:17px; }
.toc ol { list-style:none; margin:0; padding:0; }
.toc li a { display:block; padding:5px 10px; color:var(--ink); text-decoration:none; border-radius:4px; }
.toc li a:hover { background:#e6ebf1; }
.toc li a.active { background:#dbe6f1; color:#173f66; font-weight:600; }
.toc .l3 a { padding-left:26px; color:var(--muted); }
button { width:100%; margin-top:14px; padding:8px 10px; font:inherit; color:var(--accent); background:#fff;
         border:1px solid var(--accent); border-radius:4px; cursor:pointer; }
button:hover { background:#edf3f9; }
main { width:100%; max-width:1060px; margin:0 auto; padding:48px 40px 80px; }
header { margin-bottom:36px; padding-bottom:20px; border-bottom:2px solid var(--accent); }
header h1 { margin:0 0 6px; font-size:32px; line-height:1.2; }
header p { margin:0; color:var(--muted); }
main h2 { margin:52px 0 14px; font-size:24px; line-height:1.3; color:var(--accent); scroll-margin-top:20px; }
main h3 { margin:34px 0 10px; font-size:19px; line-height:1.35; scroll-margin-top:20px; }
code { padding:1px 5px; font:0.9em Consolas,Menlo,monospace; background:var(--soft); border-radius:3px; }
pre { margin:0; font:13.5px/1.5 Consolas,Menlo,monospace; white-space:pre-wrap; overflow-wrap:anywhere; }
pre code { padding:0; background:none; }
details.code { margin:16px 0 8px; border:1px solid var(--line); border-radius:4px; }
details.code summary { padding:5px 12px; font-size:13px; color:var(--muted); cursor:pointer; }
details.code .highlight { padding:12px 14px; background:var(--soft); border-top:1px solid var(--line); }
.output { margin:10px 0 18px; overflow-x:auto; }
.output > pre, .output .output_subarea > pre { padding:4px 0; }
.output img { display:block; max-width:100%; height:auto; margin:6px auto; }
table { border-collapse:collapse; margin:14px 0; font-size:14px; }
th, td { padding:6px 10px; text-align:left; vertical-align:top; border-bottom:1px solid var(--line); }
thead th { border-bottom:2px solid var(--accent); }
.pager { display:flex; justify-content:space-between; gap:24px; margin-top:64px; padding-top:18px; border-top:1px solid var(--line); }
.reports { list-style:none; padding:0; }
.reports li { padding:16px 0; border-bottom:1px solid var(--line); }
.reports a { font-size:19px; font-weight:600; }
.reports p { margin:4px 0 0; color:var(--muted); }
@media (max-width:900px) {
  .layout { display:block; }
  .toc { position:static; height:auto; border-right:0; border-bottom:1px solid var(--line); }
  main { padding:28px 18px 60px; }
}
@media print {
  .layout { display:block; }
  .toc { position:static; height:auto; background:none; border:0; break-after:page; }
  .toc button, .toc .home, .pager, details.code:not([open]) { display:none; }
  main { max-width:none; padding:0; }
  .toc li a.active { background:none; color:var(--ink); font-weight:400; }
  h2, h3 { break-after:avoid; }
  img, tr { break-inside:avoid; }
  .output { overflow:visible; }
  table { font-size:11px; }
  th, td { padding:3px 5px; }
}
"""

JS = """
const button = document.getElementById('toggle'), blocks = [...document.querySelectorAll('details.code')];
button.addEventListener('click', () => {
  const show = button.dataset.open !== '1';
  blocks.forEach(b => b.open = show);
  button.dataset.open = show ? '1' : '0';
  button.textContent = show ? 'Masquer le code' : 'Afficher le code';
});
const links = [...document.querySelectorAll('.toc li a')];
const heads = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
function mark() {
  let i = heads.findLastIndex(h => h.getBoundingClientRect().top < 120);
  if (innerHeight + scrollY >= document.body.scrollHeight - 4) i = heads.length - 1;
  links.forEach((a, j) => a.classList.toggle('active', j === Math.max(i, 0)));
}
addEventListener('scroll', mark, { passive: true }); mark();
"""


# heading_level : niveau d'un titre ; les notebooks LSTM utilisent des <h1> de taille 5 (section) ou 4 (sous-section).
def heading_level(tag):
    """1 = titre du notebook, 2 = section, 3 et plus = sous-sections."""
    font = tag.find("font")
    if tag.name == "h1" and font is not None:
        return 2 if font.get("size") == "5" else 3
    return int(tag.name[1])


# normalize_headings : uniformise les titres (h2 / h3), les numérote s'ils ne le sont pas, et renvoie le sommaire.
def normalize_headings(soup):
    """Liste (niveau, identifiant, texte) des titres du rapport."""
    found = []
    for tag in soup.select(".text_cell_render h1, .text_cell_render h2, .text_cell_render h3, .text_cell_render h4"):
        for link in tag.select("a.anchor-link"):
            link.decompose()
        level, text = heading_level(tag), " ".join(tag.get_text().split())
        if level == 1 or text.startswith("Partie 1 :"):   # déjà dans l'en-tête du rapport
            tag.decompose()
        else:
            found.append((tag, level, text))
    top = min(level for _, level, _ in found)
    numbered = any(re.match(r"\d", text) for _, _, text in found)
    toc, section, sub = [], 0, 0
    for i, (tag, level, text) in enumerate(found):
        main = level == top or text.startswith("Conclusion")
        if main:
            section, sub = section + 1, 0
        else:
            sub += 1
        if not numbered:
            text = f"{section}. {text}" if main else f"{section}.{sub} {text}"
        tag.name, tag.attrs, tag.string = "h2" if main else "h3", {"id": f"section-{i + 1}"}, text
        toc.append((2 if main else 3, f"section-{i + 1}", text))
    return toc


# clean_cells : code repliable, numéros de cellules retirés, sorties regroupées dans un bloc défilable.
def clean_cells(soup):
    """Met les cellules du notebook en forme de rapport."""
    for prompt in soup.select(".prompt"):
        prompt.decompose()
    for area in soup.select(".input"):
        code = area.select_one(".highlight")
        details = soup.new_tag("details", attrs={"class": "code"})
        summary = soup.new_tag("summary")
        summary.string = "Code"
        details.append(summary)
        if code is not None and code.get_text().strip():
            details.append(code.extract())
            area.replace_with(details)
        else:
            area.decompose()
    for output in soup.select(".output_wrapper"):
        output["class"] = "output"
    for table in soup.select("table[border]"):
        del table["border"]
    for table in soup.select("table.dataframe"):   # styles ajoutés par pandas ; ceux du schéma scikit-learn sont gardés
        for style in table.parent.select("style"):
            style.decompose()


# link_reports : les noms de notebooks cités dans le texte deviennent des liens vers leur rapport.
def link_reports(soup, current):
    """Liens entre les rapports."""
    for code in soup.select(".text_cell_render code"):
        name = code.get_text().removesuffix(".ipynb")
        if name in REPORTS and name != current:
            code.wrap(soup.new_tag("a", href=f"{name}.html"))


# page : document HTML complet et autonome (styles et images inclus).
def page(title, body, script=""):
    """Squelette HTML commun aux rapports et à la page d'accueil."""
    style = CSS + HtmlFormatter(style="default").get_style_defs(".highlight").replace("background: #f8f8f8;", "")
    return (f'<!DOCTYPE html>\n<html lang="fr">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{escape(title)}</title>\n'
            f"<style>{style}</style>\n</head>\n<body>\n{body}\n<script>{script}</script>\n</body>\n</html>\n")


# pager : liens vers le rapport précédent et le suivant.
def pager(name):
    """Navigation en bas de page."""
    names = list(REPORTS)
    i = names.index(name)
    before = f'<a href="{names[i - 1]}.html">← {escape(REPORTS[names[i - 1]][1])}</a>' if i > 0 else "<span></span>"
    after = f'<a href="{names[i + 1]}.html">{escape(REPORTS[names[i + 1]][1])} →</a>' if i + 1 < len(names) else ""
    return f'<nav class="pager">{before}{after}</nav>'


# export_report : convertit un notebook en rapport et renvoie le nombre d'entrées du sommaire.
def export_report(name):
    """Écrit reports/<name>.html."""
    part, title, _ = REPORTS[name]
    html, _ = HTMLExporter(template_name="basic").from_filename(str(ROOT / "notebooks" / f"{name}.ipynb"))
    soup = BeautifulSoup(html, "html.parser")
    toc = normalize_headings(soup)
    clean_cells(soup)
    link_reports(soup, name)
    items = "".join(f'<li class="l{level}"><a href="#{anchor}">{escape(text)}</a></li>' for level, anchor, text in toc)
    body = (f'<div class="layout">\n<nav class="toc" aria-label="Sommaire"><a class="home" href="index.html">← Tous les rapports</a>'
            f'<h2>Sommaire</h2><ol>{items}</ol><button id="toggle" type="button">Afficher le code</button></nav>\n'
            f"<main><header><h1>{escape(title)}</h1><p>{part} · Atelier 1 : Traitement de données textuelles · "
            f"M2 Data Science, Machine Learning 2</p></header>\n{soup}\n{pager(name)}</main>\n</div>")
    (OUTPUT_DIR / f"{name}.html").write_text(page(title, body, JS), encoding="utf-8")
    return len(toc)


# export_index : page d'accueil avec la liste des rapports.
def export_index():
    """Écrit reports/index.html."""
    items = "".join(f'<li><a href="{name}.html">{escape(title)}</a><p>{part}. {escape(text)}</p></li>'
                    for name, (part, title, text) in REPORTS.items())
    body = (f"<main><header><h1>Atelier 1 : Traitement de données textuelles</h1>"
            f"<p>M2 Data Science, Machine Learning 2 · Université Claude Bernard Lyon 1</p></header>"
            f'<ol class="reports">{items}</ol></main>')
    (OUTPUT_DIR / "index.html").write_text(page("Atelier 1 : rapports", body), encoding="utf-8")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    for report in REPORTS:
        print(f"reports/{report}.html : {export_report(report)} entrées au sommaire")
    export_index()
    print("reports/index.html")
