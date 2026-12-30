"""
Génère le portefeuille synthétique de l'outil métier (tools/synthetic_data.sqlite).

    python tools/seed_data.py

Aucune donnée réelle. La base joue le rôle des DISPOSITIONS PARTICULIÈRES : garanties
souscrites, franchises, plafonds, conducteurs, échéance. Les noms de garanties reprennent
ceux des CG fournies, pour que l'agent puisse rapprocher les deux.

Les 9 premiers contrats sont écrits à la main (scénarios de démonstration), les autres
sont tirés au sort sous contraintes (âge du permis, sinistre postérieur à l'effet,
indemnité versée seulement si la garantie est souscrite).
"""
from __future__ import annotations

import os
import random
import sqlite3
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "synthetic_data.sqlite")
REF = date(2026, 12, 30)            # date de génération : la base est reproductible

SCHEMA = """
CREATE TABLE clients (client_id TEXT PRIMARY KEY, nom TEXT, prenom TEXT, date_naissance TEXT, ville TEXT);
CREATE TABLE contrats (contrat_id TEXT PRIMARY KEY, client_id TEXT REFERENCES clients, produit TEXT, formule TEXT,
    date_effet TEXT, statut TEXT, cotisation_annuelle REAL, franchise_conducteur_novice REAL);
CREATE TABLE garanties (contrat_id TEXT REFERENCES contrats, garantie TEXT, franchise REAL, plafond REAL,
    PRIMARY KEY (contrat_id, garantie));
CREATE TABLE conducteurs (contrat_id TEXT REFERENCES contrats, nom TEXT, role TEXT, date_permis TEXT);
CREATE TABLE sinistres (sinistre_id TEXT PRIMARY KEY, contrat_id TEXT REFERENCES contrats, garantie TEXT,
    date_sinistre TEXT, montant_dommage REAL, indemnite_versee REAL, statut TEXT);
"""

# formule -> [(garantie, franchise, plafond)] ; plafond None = sans limitation de somme
RC = ("Responsabilité civile", 0, None)
AUTO = {
    "Tiers": [RC],
    "Tiers étendu": [RC, ("Bris des glaces", 80, 1500), ("Vol", 400, 20000), ("Incendie-Explosion-Tempête", 400, 20000)],
    "Tous risques": [RC, ("Bris des glaces", 50, 2500), ("Vol", 350, 30000),
                     ("Incendie-Explosion-Tempête", 350, 30000), ("Dommages Tous Accidents", 350, 30000)],
}


def _mrh(f: float, *names: str):
    limits = {"Vol - Vandalisme : Dommages mobiliers": 25000, "Incendie et événements assimilés": 250000}
    return [(n, f, limits.get(n)) for n in names]


INC, CLIM, EAU = "Incendie et événements assimilés", "Événements climatiques - Gel", "Dégâts des eaux"
VOL, GLACE = "Vol - Vandalisme : Dommages mobiliers", "Bris des glaces"
MRH = {"Essentielle": (INC, CLIM, EAU), "Confort": (INC, CLIM, EAU, VOL), "Intégrale": (INC, CLIM, EAU, VOL, GLACE)}

# (id, nom, prénom, naissance, ville, produit, formule, effet, statut, cotisation, garanties, franchise novice, conducteurs)
SCENARIOS = [
    ("CT00011", "Lemoine", "Élodie", "1977-03-30", "Lille", "MRH", "Intégrale", "2021-04-27", "en vigueur", 325.0,
     _mrh(150, *MRH["Intégrale"]), None, []),                               # tempête : franchise 150 < minimum CG
    ("CT00021", "Rousseau", "Karim", "1986-04-08", "Lyon", "AUTO", "Tiers étendu", "2023-04-15", "en vigueur", 565.0,
     AUTO["Tiers étendu"], 800, [("Karim Rousseau", "principal", "2006-10-20")]),
    ("CT00031", "Marchand", "Hugo", "1979-02-23", "Nantes", "AUTO", "Tous risques", "2024-06-29", "en vigueur", 987.0,
     AUTO["Tous risques"], 800, [("Hugo Marchand", "principal", "1998-08-01"),
                                 ("Léa Marchand", "secondaire", "2025-09-03")]),         # conductrice novice
    ("CT00061", "Marchand", "Sonia", "1990-07-25", "Bordeaux", "SNR", "AS 3", "2024-12-01", "en vigueur", 640.0,
     [("Soins courants", 0, None), ("Hospitalisation", 0, None), ("Optique", 0, None), ("Dentaire", 0, None)], None, []),
    ("CT00071", "Bertrand", "Hugo", "1972-11-07", "Toulouse", "MRH", "Essentielle", "2020-02-03", "en vigueur", 286.0,
     _mrh(300, *MRH["Essentielle"]), None, []),                             # bris des glaces NON souscrit
    ("CT00081", "Chevalier", "Nadia", "1976-09-29", "Toulouse", "AUTO", "Tous risques", "2023-07-03", "suspendu", 861.0,
     AUTO["Tous risques"], 800, [("Nadia Chevalier", "principal", "1996-02-26")]),
    ("CT00091", "Haddad", "Amel", "1989-04-06", "Rennes", "MRH", "Confort", "2023-05-15", "en vigueur", 377.0,
     _mrh(250, *MRH["Confort"]), None, []),
    ("CT00131", "Sadi", "Manon", "1992-07-10", "Marseille", "AUTO", "Tiers", "2022-10-15", "en vigueur", 412.0,
     AUTO["Tiers"], 800, [("Manon Sadi", "principal", "2012-01-08")]),      # vol NON souscrit
    ("CT00151", "Ferrand", "Inès", "1981-04-19", "Nantes", "SR", "CS2", "2019-03-01", "en vigueur", 351.0,
     [("Soins courants", 0, None), ("Hospitalisation", 0, None), ("Optique", 0, None), ("Dentaire", 0, None)], None, []),
]

NOMS = ["Nguyen", "Perrin", "Vidal", "Bouchard", "Garnier", "Morel", "Diallo", "Lefèvre"]
PRENOMS = ["Camille", "Youssef", "Marc", "Théo", "Julien", "Chloé", "Samir", "Claire"]
VILLES = ["Lyon", "Marseille", "Nantes", "Lille", "Strasbourg", "Dijon"]


def _random_contracts(rng: random.Random) -> list:
    out = []
    used = {s[0] for s in SCENARIOS}
    for i in range(1, 25):
        kid = f"CT{i:04d}1"
        if kid in used:
            continue
        nom, prenom = rng.choice(NOMS), rng.choice(PRENOMS)
        birth = REF - timedelta(days=rng.randint(26 * 365, 66 * 365))
        effet = REF - timedelta(days=rng.randint(120, 2800))
        produit = rng.choice(["AUTO", "AUTO", "MRH", "MRH", "SNR", "SR"])
        novice, drivers = None, []
        if produit == "AUTO":
            formule = rng.choice(list(AUTO))
            gar, novice = AUTO[formule], 800
            permis = birth + timedelta(days=rng.randint(18 * 366, 24 * 366))
            drivers = [(f"{prenom} {nom}", "principal", min(permis, effet - timedelta(days=30)).isoformat())]
        elif produit == "MRH":
            formule = rng.choice(list(MRH))
            gar = _mrh(rng.choice([150, 250, 300]), *MRH[formule])
        else:
            formule = f"AS {rng.randint(1, 6)}" if produit == "SNR" else f"CS{rng.randint(1, 3)}"
            effet = effet.replace(day=1)
            gar = [(g, 0, None) for g in ("Soins courants", "Hospitalisation", "Optique", "Dentaire")]
        out.append((kid, nom, prenom, birth.isoformat(), rng.choice(VILLES), produit, formule, effet.isoformat(),
                    "en vigueur", round(rng.uniform(220, 1100), 2), gar, novice, drivers))
    return out


def seed(db_path: str = DB_PATH) -> dict:
    rng = random.Random(20260112)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    n_claims = 0
    contracts = sorted(SCENARIOS + _random_contracts(rng))
    for (kid, nom, prenom, birth, ville, produit, formule, effet, statut, prime, gar, novice, drivers) in contracts:
        cid = "CL" + kid[2:6]
        conn.execute("INSERT INTO clients VALUES (?,?,?,?,?)", (cid, nom, prenom, birth, ville))
        conn.execute("INSERT INTO contrats VALUES (?,?,?,?,?,?,?,?)",
                     (kid, cid, produit, formule, effet, statut, prime, novice))
        conn.executemany("INSERT INTO garanties VALUES (?,?,?,?)", [(kid, *g) for g in gar])
        conn.executemany("INSERT INTO conducteurs VALUES (?,?,?,?)", [(kid, *d) for d in drivers])
        start = date.fromisoformat(effet)
        for _ in range(rng.randint(0, 2)):
            name, franchise, plafond = rng.choice(gar)
            day = start + timedelta(days=rng.randint(10, max(11, (REF - start).days - 5)))
            amount = round(rng.uniform(60, 400) if produit in ("SR", "SNR") else rng.uniform(300, 4000), 2)
            state = rng.choice(["indemnisé", "en cours", "indemnisé"])
            paid = round(max(0.0, min(amount - franchise, plafond or amount)), 2) if state == "indemnisé" else 0.0
            n_claims += 1
            conn.execute("INSERT INTO sinistres VALUES (?,?,?,?,?,?,?)",
                         (f"SI{n_claims:05d}", kid, name, day.isoformat(), amount, paid, state))
    conn.commit()
    conn.close()
    return {"contrats": len(contracts), "sinistres": n_claims}


if __name__ == "__main__":
    print("Portefeuille synthétique :", seed(), "->", DB_PATH)
