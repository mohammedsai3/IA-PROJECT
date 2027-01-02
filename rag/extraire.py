"""Extrait le texte des pages utiles du corpus et garde la source de chaque page."""
import csv
import html
import json
import re
from pathlib import Path

import pypdfium2 as pdfium

RACINE = Path(__file__).resolve().parent.parent
INVENTAIRE = RACINE / "corpus" / "inventaire.csv"
SORTIE = RACINE / "data" / "rag" / "pages.jsonl"


def lire_plages(texte):
    """Transforme « 1;25;35-37 » en [1, 25, 35, 36, 37]."""
    pages = []
    for morceau in texte.split(";"):
        if "-" in morceau:
            debut, fin = morceau.split("-")
            pages.extend(range(int(debut), int(fin) + 1))
        else:
            pages.append(int(morceau))
    return pages


def nettoyer(texte):
    """Retire les balises HTML et les espaces inutiles."""
    texte = re.sub(r"<br\s*/?>", "\n", texte)
    texte = re.sub(r"</?[a-zA-Z][^>]*>", " ", texte)
    texte = html.unescape(texte).replace("\xa0", " ")
    # Mots coupés en fin de ligne : « ci-dessus » garde son tiret, « Pen-sez » non
    texte = re.sub(r"\bci[\x02\ufffe\u00ad]", "ci-", texte)
    texte = re.sub(r"[\x02\ufffe\u00ad]", "", texte)
    # Puces des listes
    texte = re.sub(r"[\ue000-\uf8ff]", "- ", texte)
    lignes = [re.sub(r"[ \t]+", " ", ligne).strip() for ligne in texte.splitlines()]
    return "\n".join(ligne for ligne in lignes if ligne)


def extraire_pdf(chemin, pages_utiles):
    """Renvoie une liste de couples (repère, texte) pour les pages demandées."""
    pdf = pdfium.PdfDocument(chemin)
    resultats = []
    for numero in lire_plages(pages_utiles):
        if numero > len(pdf):
            print(f"  ATTENTION : la page {numero} n'existe pas dans {chemin.name}")
            continue
        texte = pdf[numero - 1].get_textpage().get_text_bounded()
        resultats.append((f"page {numero}", nettoyer(texte)))
    pdf.close()
    return resultats


def extraire_fiches(chemin):
    """Renvoie une liste de couples (repère, texte) pour les fiches de l'ADEME."""
    resultats = []
    with open(chemin, encoding="utf-8-sig", newline="") as fichier:
        for fiche in csv.DictReader(fichier):
            consigne = nettoyer(fiche["Qu'est-ce_que_j'en_fais_?"])
            if not consigne:
                continue
            texte = f"{fiche['Nom']}\n"
            if fiche["Synonymes_existants"]:
                texte += f"Autres noms : {fiche['Synonymes_existants']}\n"
            texte += f"Consigne : {consigne}"
            resultats.append((f"fiche {fiche['ID']}", texte))
    return resultats


def trouver_fichier(identifiant):
    """Trouve le fichier du document dans corpus/pdf ou corpus/donnees."""
    return next((RACINE / "corpus").glob(f"*/{identifiant}_*"))


def main():
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(INVENTAIRE, encoding="utf-8-sig", newline="") as fichier:
        documents = list(csv.DictReader(fichier))

    total = 0
    with open(SORTIE, "w", encoding="utf-8") as sortie:
        for doc in documents:
            chemin = trouver_fichier(doc["id"])
            if chemin.suffix == ".csv":
                elements = extraire_fiches(chemin)
            else:
                elements = extraire_pdf(chemin, doc["pages_utiles"])

            caracteres = 0
            pages_pauvres = []
            for repere, texte in elements:
                caracteres += len(texte)
                if chemin.suffix == ".pdf" and len(texte) < 100:
                    pages_pauvres.append(repere)
                ligne = {
                    "doc_id": doc["id"],
                    "document": doc["titre"],
                    "organisme": doc["organisme"],
                    "pays": doc["pays"],
                    "date": doc["date"],
                    "lien": doc["lien"],
                    "repere": repere,
                    "texte": texte,
                }
                sortie.write(json.dumps(ligne, ensure_ascii=False) + "\n")

            total += len(elements)
            print(f"{doc['id']} : {len(elements)} elements, {caracteres} caracteres")
            if pages_pauvres:
                print(f"  A VERIFIER, peu de texte : {', '.join(pages_pauvres)}")

    print(f"Total : {total} elements dans {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
