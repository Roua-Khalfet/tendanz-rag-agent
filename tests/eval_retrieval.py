"""
Mesure de la recherche : la bonne page est-elle dans les k premiers extraits ?

    python tests/eval_retrieval.py            # nécessite l'index (python cli.py init)
    python tests/eval_retrieval.py --compare  # avec et sans reclassement

Pages = rang dans le PDF fourni. Réponses attendues relevées à la main dans les CG.
Seule la recherche est évaluée (pas de LLM, aucun coût).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tendanz_rag.agent import detect_products  # noqa: E402
from tendanz_rag.store import KnowledgeBase  # noqa: E402

# (question, document, pages acceptées, texte que l'extrait doit contenir)
CASES = [
    ("Le bris de glace est-il couvert par le contrat habitation ?", "cg4mrh", {20}, "bris accidentel"),
    ("Quelle franchise pour le bris de glace en habitation ?", "cg4mrh", {21, 66}, "franchise générale"),
    ("Quelles vitres ne sont pas couvertes par le contrat habitation ?", "cg4mrh", {21}, "vitraux"),
    ("Mon pare-brise est fissuré, suis-je couvert ?", "cg3auto", {7}, "parebrises"),
    ("Quelle franchise s'applique en cas de tempête sur ma maison ?", "cg4mrh", {66}, "230 euros"),
    ("Sous combien de jours déclarer un vol de voiture ?", "cg3auto", {17}, "2 jours ouvrés"),
    ("Délai pour déclarer un sinistre habitation ?", "cg4mrh", {43}, "10 jours"),
    ("Préavis pour résilier mon assurance auto à l'échéance ?", "cg3auto", {14}, "un mois"),
    ("Préavis pour résilier mon contrat habitation ?", "cg4mrh", {67}, "deux mois"),
    ("Préavis de résiliation du contrat santé responsable ?", "cg2sr", {1}, "préavis de deux"),
    ("Résilier mon contrat santé non responsable à l'échéance", "cg1snr", {8}, "deux (2) mois"),
    ("Quel préavis si c'est l'assureur auto qui résilie à l'échéance ?", "cg3auto", {15}, "deux mois"),
    ("Taux de remboursement d'une consultation OPTAM en santé non responsable", "cg1snr", {1}, "médecins adhérents"),
    ("Que rembourse le contrat santé responsable ?", "cg2sr", {1, 2}, "remboursement"),
    ("Exclusions du contrat santé responsable", "cg2sr", {2}, "esthétique"),
    ("Indemnité réduite de moitié si l'antivol n'est pas justifié", "cg3auto", {8}, "50 %"),
    ("Que couvre la garantie dégâts des eaux ?", "cg4mrh", {13, 14, 15}, "eau"),
    ("Le contrat est-il suspendu en cas de cotisation auto impayée ?", "cg3auto", {17}, "trente jours"),
    ("Définition de la franchise en assurance auto", "cg3auto", {2}, "part de l’indemnité"),
    ("Qu'est-ce que la vétusté pour le contrat habitation ?", "cg4mrh", {10}, "dépréciation"),
    ("Vétusté appliquée aux appareils électriques en habitation", "cg4mrh", {46}, "10 %"),
    ("Délai d'attente du contrat santé non responsable", "cg1snr", {1, 10}, "ticket mod"),
]


def rank(kb: KnowledgeBase, case, k: int = 10, rr: bool = True):
    question, doc, pages, needle = case
    for i, h in enumerate(kb.search(question, k=k, products=detect_products(question), use_reranker=rr), start=1):
        c = h.chunk
        if c.doc_id == doc and any(c.page_start <= p <= c.page_end for p in pages) and needle.lower() in c.text.lower():
            return i
    return None


if __name__ == "__main__":
    kb = KnowledgeBase(os.path.join(ROOT, "storage"))
    for rr in ([False, True] if "--compare" in sys.argv else [True]):
        ranks = [(rank(kb, c, rr=rr), c) for c in CASES]
        n = len(ranks)
        print("Avec reclassement" if rr else "Sans reclassement")
        for r, c in ranks:
            if rr:
                print(f"{'rang ' + str(r) if r else 'ABSENT':>8}  {c[0]}")
        for k in (1, 3, 6):
            print(f"  rappel@{k} : {sum(bool(r and r <= k) for r, _ in ranks)}/{n}")
        print(f"  MRR : {sum(1 / r for r, _ in ranks if r) / n:.2f}")
