"""
Génère les données synthétiques de l'outil métier « dossier contrat & indemnisation ».

Aucune donnée réelle : contrats, sinistres et règles de calcul sont inventés
pour l'exercice. Les règles sont paramétrables dans tools/rules.json.

    python tools/seed_data.py
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "synthetic_data.sqlite")
RULES_PATH = os.path.join(HERE, "rules.json")

RULES = {
    "commentaire": "Règles de calcul SYNTHÉTIQUES (hypothèses d'exercice), à ne pas confondre avec le contenu des CG.",
    "franchise_type_auto": 350.0,
    "franchise_type_auto_jeune_conducteur": 800.0,
    "seuil_jeune_conducteur_annees_permis": 3,
    "franchise_type_mrh": 300.0,
    "franchise_type_sante": 0.0,
    "plafond_vehicule_neuf_mois": 24,
    "vetuste_par_annee": 0.05,
    "vetuste_plafond": 0.40,
    "delai_declaration_jours": 5,
    "taux_tm_standard": 0.20,
}

PRODUITS = {
    "AUTO": {"libelle": "Automobile", "franchise_type": 350.0, "plafond": 45000.0},
    "MRH": {"libelle": "Multirisque habitation", "franchise_type": 300.0, "plafond": 60000.0},
    "SNR": {"libelle": "Santé non responsable", "franchise_type": 0.0, "plafond": 10000.0},
    "SR": {"libelle": "Santé responsable", "franchise_type": 0.0, "plafond": 12000.0},
}

PRENOMS = ["Camille", "Nadia", "Youssef", "Léa", "Marc", "Sonia", "Théo", "Inès", "Hugo", "Amel",
           "Julien", "Chloé", "Karim", "Élodie", "Samir", "Manon"]
NOMS = ["Bertrand", "Haddad", "Lemoine", "Ferrand", "Bouchard", "Nguyen", "Perrin", "Sadi",
        "Marchand", "Vidal", "Rousseau", "Chevalier"]
VILLES = ["Lyon", "Marseille", "Nantes", "Toulouse", "Lille", "Bordeaux", "Rennes", "Strasbourg"]

GARANTIES = {
    "AUTO": [["tous risques"], ["tiers", "bris de glace"], ["tiers"], ["tous risques", "assistance"]],
    "MRH": [["incendie", "dégâts des eaux", "vol"], ["incendie", "dégâts des eaux", "bris de glace"],
            ["incendie", "vol", "responsabilité civile"]],
    "SNR": [["hospitalisation", "soins courants", "optique"], ["hospitalisation", "dentaire", "optique"]],
    "SR": [["hospitalisation", "soins courants", "optique", "dentaire"]],
}

TYPES_SINISTRE = {
    "AUTO": ["collision", "bris de glace", "vol", "incendie", "catastrophe naturelle"],
    "MRH": ["dégâts des eaux", "incendie", "vol", "bris de glace", "tempête"],
    "SNR": ["hospitalisation", "optique", "dentaire", "soins courants"],
    "SR": ["hospitalisation", "optique", "dentaire", "soins courants"],
}


def _seed():
    rng = random.Random(20260112)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE clients (
            client_id TEXT PRIMARY KEY, nom TEXT, prenom TEXT, date_naissance TEXT,
            ville TEXT, anciennete_annees INTEGER, nb_sinistres_3ans INTEGER
        );
        CREATE TABLE contrats (
            contrat_id TEXT PRIMARY KEY, client_id TEXT, produit TEXT, formule TEXT,
            date_effet TEXT, prime_annuelle REAL, franchise REAL,
            plafond REAL, garanties TEXT, option_bris_glace INTEGER
        );
        CREATE TABLE sinistres (
            sinistre_id TEXT PRIMARY KEY, contrat_id TEXT, date_sinistre TEXT,
            type TEXT, montant_estime REAL, montant_indemnise REAL, statut TEXT
        );
        CREATE TABLE conducteurs (
            contrat_id TEXT, client_id TEXT, lien TEXT, date_permis TEXT, conducteur_principal INTEGER
        );
        """
    )

    produits = ["AUTO", "AUTO", "MRH", "MRH", "SNR", "SR"]
    clients, contrats, sinistres, conducteurs = [], [], [], []
    today = date(2026, 12, 30)

    for i in range(1, 25):
        cid = f"CL{i:04d}"
        prenom, nom = rng.choice(PRENOMS), rng.choice(NOMS)
        naiss = today - timedelta(days=rng.randint(25 * 365, 60 * 365))
        clients.append((cid, nom, prenom, naiss.isoformat(), rng.choice(VILLES),
                        rng.randint(1, 12), rng.randint(0, 3)))

        for j, produit in enumerate([rng.choice(produits)]):
            kid = f"CT{i:04d}{j + 1}"
            effet = today - timedelta(days=rng.randint(60, 3000))
            prime = round(rng.uniform(180, 1200), 2)
            garanties = rng.choice(GARANTIES[produit])
            contrats.append((
                kid, cid, produit, " ".join(garanties).capitalize(),
                effet.isoformat(), prime, PRODUITS[produit]["franchise_type"],
                PRODUITS[produit]["plafond"], ",".join(garanties),
                1 if "bris de glace" in garanties else 0,
            ))
            # conducteur principal
            permis = effet - timedelta(days=rng.randint(30, 6000))
            conducteurs.append((kid, cid, "titulaire", permis.isoformat(), 1))
            if produit == "AUTO" and rng.random() < 0.5:
                # conducteur secondaire, parfois jeune conducteur (permis < 3 ans)
                dpermis = today - timedelta(days=rng.randint(20, 900))
                conducteurs.append((kid, cid, "conducteur secondaire", dpermis.isoformat(), 0))

            for k in range(rng.randint(0, 2)):
                sid = f"SI{i:04d}{j + 1}{k + 1}"
                ds = today - timedelta(days=rng.randint(5, 900))
                typ = rng.choice(TYPES_SINISTRE[produit])
                montant = round(rng.uniform(120, 9000), 2)
                statut = rng.choice(["indemnisé", "en cours", "refusé"])
                indemn = round(max(0.0, montant - PRODUITS[produit]["franchise_type"]), 2) if statut == "indemnisé" else 0.0
                sinistres.append((sid, kid, ds.isoformat(), typ, montant, indemn, statut))

    cur.executemany("INSERT INTO clients VALUES (?,?,?,?,?,?,?)", clients)
    cur.executemany("INSERT INTO contrats VALUES (?,?,?,?,?,?,?,?,?,?)", contrats)
    cur.executemany("INSERT INTO sinistres VALUES (?,?,?,?,?,?,?)", sinistres)
    cur.executemany("INSERT INTO conducteurs VALUES (?,?,?,?,?)", conducteurs)
    conn.commit()
    conn.close()

    with open(RULES_PATH, "w", encoding="utf-8") as f:
        json.dump(RULES, f, ensure_ascii=False, indent=2)
    print(f"Base synthétique créée : {DB_PATH}")
    print(f"  {len(clients)} clients, {len(contrats)} contrats, {len(sinistres)} sinistres, {len(conducteurs)} conducteurs")
    print(f"Règles écrites : {RULES_PATH}")


if __name__ == "__main__":
    _seed()
