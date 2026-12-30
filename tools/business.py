"""
Logique de l'outil métier « Dispositions Particulières » (sans dépendance à MCP).

Les CG renvoient sans cesse aux Dispositions Particulières pour la franchise, le plafond
ou les garanties souscrites. Ce module fournit ce maillon manquant et les calculs associés.

Principe : l'outil ne contient aucune règle d'indemnisation des CG. Quand un calcul en dépend (préavis,
franchise minimale, réduction d'indemnité, taux de remboursement), la valeur est un
PARAMÈTRE que l'agent doit lire dans les CG et citer. L'outil complète le RAG sans le doubler.
"""
from __future__ import annotations

import calendar
import json
import os
import sqlite3
import unicodedata
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("TENDANZ_BUSINESS_DB", os.path.join(HERE, "synthetic_data.sqlite"))
RULES_PATH = os.path.join(HERE, "rules.json")
NOTICE = "Données synthétiques ; estimation d'aide à la décision, à valider par un gestionnaire."


# --------------------------------------------------------------------------- utilitaires

def _connect() -> sqlite3.Connection:
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError("Base synthétique absente : lancez « python tools/seed_data.py ».")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _rules() -> dict:
    with open(RULES_PATH, encoding="utf-8") as f:
        return json.load(f)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _date(value: Optional[str], label: str) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label} : format attendu AAAA-MM-JJ, reçu « {value} ».") from None


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def _full_years(start: date, end: date) -> int:
    return end.year - start.year - ((end.month, end.day) < (start.month, start.day))


def _next_renewal(product: str, effet: date, today: date) -> date:
    """Prochaine échéance. SR : 12 mois puis 1er janvier (art. 4 des CG SR) ; sinon date anniversaire."""
    first = _add_months(effet, 12)
    if product == "SR" and today >= first:
        return date(today.year + 1, 1, 1)
    due = first
    n = 1
    while due <= today:
        n += 1
        due = _add_months(effet, 12 * n)
    return due


def _contract(conn: sqlite3.Connection, contract_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM contrats WHERE contrat_id = ?", ((contract_id or "").strip().upper(),)).fetchone()
    if row is None:
        raise ValueError(f"Contrat « {contract_id} » introuvable dans le portefeuille.")
    return row


# Vocabulaire courant -> début du nom de garantie (normalisé)
_SYNONYMS = {
    "bris de glace": "bris des glaces", "pare-brise": "bris des glaces", "pare brise": "bris des glaces",
    "vitre": "bris des glaces", "cambriolage": "vol", "vandalisme": "vol", "tempete": "tempete", "grele": "tempete",
    "orage": "tempete", "gel": "tempete", "degat des eaux": "degats des eaux", "fuite": "degats des eaux",
    "collision": "dommages tous accidents", "accident": "dommages tous accidents", "incendie": "incendie",
}


def _find_guarantee(rows: List[sqlite3.Row], asked: str) -> Optional[sqlite3.Row]:
    want = _norm(asked).strip()
    if not want:
        return None
    for r in rows:
        if _norm(r["garantie"]) == want:
            return r
    target = next((v for k, v in _SYNONYMS.items() if k in want), want)
    for r in rows:
        name = _norm(r["garantie"])
        if target == "tempete" and ("climatique" in name or "tempete" in name):
            return r
        if name.startswith(target) or want.startswith(name):
            return r
    return None


# --------------------------------------------------------------------------- 1. dossier

def get_contract(contract_id: Optional[str] = None, client_name: Optional[str] = None,
                 today: Optional[date] = None) -> Dict[str, Any]:
    """Dispositions Particulières d'un contrat, ou des contrats d'un client."""
    if not contract_id and not client_name:
        raise ValueError("Indiquez un identifiant de contrat (ex. CT00021) ou un nom de client.")
    today = today or date.today()
    seuil = _rules()["novice_annees_permis"]
    conn = _connect()
    try:
        if contract_id:
            rows = [_contract(conn, contract_id)]
        else:
            words = set(_norm(client_name).replace("-", " ").split()) - {"m", "mr", "mme", "monsieur", "madame"}
            rows = [r for r in conn.execute("SELECT k.*, c.nom, c.prenom FROM contrats k JOIN clients c USING (client_id)")
                    if words and words <= set(_norm(f"{r['nom']} {r['prenom']}").split())]
            if not rows:
                raise ValueError(f"Aucun client ne correspond à « {client_name} ».")
        out = []
        for r in rows:
            effet = date.fromisoformat(r["date_effet"])
            client = conn.execute("SELECT nom, prenom, ville FROM clients WHERE client_id=?", (r["client_id"],)).fetchone()
            item = {
                "contrat_id": r["contrat_id"], "client": f"{client['prenom']} {client['nom']} ({client['ville']})",
                "produit": r["produit"], "formule": r["formule"], "statut": r["statut"], "date_effet": r["date_effet"],
                "annee_adhesion_en_cours": _full_years(effet, today) + 1,
                "prochaine_echeance": _next_renewal(r["produit"], effet, today).isoformat(),
                "cotisation_annuelle_eur": r["cotisation_annuelle"],
                "garanties_souscrites": [
                    {"garantie": g["garantie"], "franchise_eur": g["franchise"],
                     "plafond_eur": g["plafond"] if g["plafond"] is not None else "sans limitation de somme"}
                    for g in conn.execute("SELECT * FROM garanties WHERE contrat_id=?", (r["contrat_id"],))],
                "sinistres": [dict(s) for s in conn.execute(
                    "SELECT sinistre_id, garantie, date_sinistre, montant_dommage, indemnite_versee, statut "
                    "FROM sinistres WHERE contrat_id=? ORDER BY date_sinistre DESC", (r["contrat_id"],))],
            }
            if r["produit"] == "AUTO":
                item["franchise_conducteur_novice_eur"] = r["franchise_conducteur_novice"]
                item["conducteurs"] = []
                for d in conn.execute("SELECT * FROM conducteurs WHERE contrat_id=?", (r["contrat_id"],)):
                    years = _full_years(date.fromisoformat(d["date_permis"]), today)
                    item["conducteurs"].append({
                        "nom": d["nom"], "role": d["role"], "date_permis": d["date_permis"],
                        "annees_de_permis": years, "conducteur_novice": years < seuil})
                item["definition_novice"] = f"permis de moins de {seuil} ans (règle interne, absente des CG)"
            out.append(item)
        return {"date_du_jour": today.isoformat(), "contrats": out, "avertissement": NOTICE}
    finally:
        conn.close()


# --------------------------------------------------------------------------- 2. sinistre

def _working_days(start: date, end: date) -> int:
    """Jours du lundi au vendredi écoulés après `start` (jours fériés non déduits)."""
    return sum((start + timedelta(days=i)).weekday() < 5 for i in range(1, (end - start).days + 1))


def estimate_claim(contract_id: str, guarantee: str, damage_amount: float,
                   claim_date: Optional[str] = None, declaration_date: Optional[str] = None,
                   novice_driver: bool = False, minimum_franchise: float = 0.0,
                   wear_rate_pct: float = 0.0, reduction_pct: float = 0.0,
                   today: Optional[date] = None) -> Dict[str, Any]:
    """Contrôle la garantie puis estime : montant - vétusté - franchise, plafond, puis réduction."""
    if damage_amount <= 0:
        raise ValueError("Le montant du dommage doit être positif.")
    if not (0 <= wear_rate_pct <= 100 and 0 <= reduction_pct <= 100) or minimum_franchise < 0:
        raise ValueError("Taux attendus entre 0 et 100 et franchise minimale positive.")
    today = today or date.today()
    conn = _connect()
    try:
        c = _contract(conn, contract_id)
        if c["produit"] in ("SR", "SNR"):
            raise ValueError("Contrat santé : utilisez estimate_health_refund.")
        rows = conn.execute("SELECT * FROM garanties WHERE contrat_id=?", (c["contrat_id"],)).fetchall()
    finally:
        conn.close()

    happened, declared = _date(claim_date, "claim_date"), _date(declaration_date, "declaration_date")
    if happened and happened > today or declared and declared > today:
        raise ValueError("Une date de sinistre ou de déclaration est dans le futur.")
    if happened and declared and declared < happened:
        raise ValueError("La déclaration ne peut pas précéder le sinistre.")

    g = _find_guarantee(rows, guarantee)
    res: Dict[str, Any] = {
        "contrat_id": c["contrat_id"], "produit": c["produit"], "formule": c["formule"], "statut_contrat": c["statut"],
        "garantie_demandee": guarantee, "garantie_souscrite": bool(g), "montant_dommage_eur": round(damage_amount, 2)}
    blockers, checks = [], []
    if not g:
        blockers.append("Garantie non souscrite : " + ", ".join(r["garantie"] for r in rows) + " seulement.")
    elif g["garantie"] == "Responsabilité civile":
        blockers.append("La responsabilité civile indemnise les tiers, pas les dommages de l'assuré.")
    if c["statut"] != "en vigueur":
        blockers.append(f"Contrat {c['statut']} à ce jour : vérifier s'il l'était à la date du sinistre.")
    if happened and happened < date.fromisoformat(c["date_effet"]):
        blockers.append(f"Sinistre antérieur à la prise d'effet du contrat ({c['date_effet']}).")
    if happened and declared:
        res["delai_declaration"] = {"jours_calendaires": (declared - happened).days,
                                    "jours_ouvres": _working_days(happened, declared)}
        checks.append("Comparer ce délai à celui prévu par les CG pour ce type de sinistre.")
    else:
        checks.append("Délai de déclaration non contrôlé (dates du sinistre et de la déclaration non fournies).")
    if blockers:
        return {**res, "indemnite_estimee_eur": 0.0, "reste_a_charge_eur": round(damage_amount, 2),
                "motifs_de_non_indemnisation": blockers, "points_a_verifier": checks, "avertissement": NOTICE}

    franchise, source = float(g["franchise"]), "Dispositions Particulières"
    if novice_driver and c["produit"] == "AUTO" and g["garantie"] == "Dommages Tous Accidents" \
            and (c["franchise_conducteur_novice"] or 0) > franchise:
        franchise, source = float(c["franchise_conducteur_novice"]), "Dispositions Particulières (conducteur novice)"
    elif novice_driver:
        checks.append("La franchise conducteur novice ne vise que la garantie Dommages Tous Accidents.")
    if minimum_franchise > franchise:
        franchise, source = float(minimum_franchise), "minimum prévu par les CG"

    steps = [f"Dommage : {damage_amount:.2f} €"]
    wear = damage_amount * wear_rate_pct / 100
    if wear:
        steps.append(f"Vétusté {wear_rate_pct:g} % : -{wear:.2f} €")
    base = max(0.0, damage_amount - wear - franchise)
    steps.append(f"Franchise ({source}) : -{franchise:.2f} € -> {base:.2f} €")
    if g["plafond"] is not None and base > g["plafond"]:
        base = float(g["plafond"])
        steps.append(f"Plafond de garantie : {base:.2f} €")
    if reduction_pct:
        base *= 1 - reduction_pct / 100
        steps.append(f"Réduction prévue par les CG {reduction_pct:g} % -> {base:.2f} €")
    return {**res, "garantie": g["garantie"], "franchise_appliquee_eur": franchise, "origine_franchise": source,
            "plafond_eur": g["plafond"] if g["plafond"] is not None else "sans limitation de somme",
            "detail_calcul": steps, "indemnite_estimee_eur": round(base, 2),
            "reste_a_charge_eur": round(damage_amount - base, 2),
            "points_a_verifier": checks + ["Exclusions et conditions de garantie des CG."], "avertissement": NOTICE}


# --------------------------------------------------------------------------- 3. santé

def estimate_health_refund(contract_id: str, act: str, expense: float, rate_pct: float,
                           other_refunds: float = 0.0) -> Dict[str, Any]:
    """Remboursement complémentaire = taux CG x base - part du régime obligatoire, limité à la dépense."""
    if expense <= 0 or rate_pct <= 0 or other_refunds < 0:
        raise ValueError("Dépense et taux doivent être positifs.")
    acts = _rules()["base_remboursement"]
    key = next((k for k in acts if _norm(k) == _norm(act)), None)
    if key is None:
        raise ValueError("Acte inconnu. Actes disponibles : " + ", ".join(acts) + ".")
    conn = _connect()
    try:
        c = _contract(conn, contract_id)
    finally:
        conn.close()
    if c["produit"] not in ("SR", "SNR"):
        raise ValueError(f"Le contrat {c['contrat_id']} est un contrat {c['produit']}, pas un contrat santé.")
    base, ro_rate = acts[key]["base_eur"], acts[key]["taux_regime_obligatoire_pct"]
    flat = min(acts[key]["participation_forfaitaire_eur"], base * ro_rate / 100)
    ro = base * ro_rate / 100                       # part RO avant participation forfaitaire
    # La participation forfaitaire (contrat responsable ou non) reste à la charge de l'assuré.
    left = max(0.0, expense - ro - other_refunds)
    refund = min(max(0.0, base * rate_pct / 100 - ro - other_refunds), left)
    return {
        "contrat_id": c["contrat_id"], "produit": c["produit"], "niveau": c["formule"], "statut_contrat": c["statut"],
        "acte": key, "depense_eur": round(expense, 2), "base_remboursement_eur": base,
        "taux_garantie_applique_pct": rate_pct,
        "detail_calcul": [
            f"Limite de garantie : {rate_pct:g} % x {base:.2f} € = {base * rate_pct / 100:.2f} € (régime obligatoire compris)",
            f"Régime obligatoire : {ro_rate:g} % x {base:.2f} € = {ro:.2f} €, dont {flat:.2f} € de participation "
            "forfaitaire retenue à l'assuré",
            f"Autres remboursements : {other_refunds:.2f} €",
            f"Complémentaire : {refund:.2f} €"],
        "remboursement_complementaire_eur": round(refund, 2),
        "reste_a_charge_eur": round(expense - (ro - flat) - other_refunds - refund, 2),
        "hypotheses": "Bases de remboursement indicatives (tools/rules.json), à vérifier ; parcours de soins respecté.",
        "avertissement": NOTICE}


# --------------------------------------------------------------------------- 4. résiliation

def termination_deadline(contract_id: str, notice_months: int, today: Optional[date] = None) -> Dict[str, Any]:
    """Date limite d'envoi pour résilier à la prochaine échéance, selon le préavis lu dans les CG."""
    if not 0 < notice_months <= 12:
        raise ValueError("Le préavis doit être compris entre 1 et 12 mois.")
    today = today or date.today()
    conn = _connect()
    try:
        c = _contract(conn, contract_id)
    finally:
        conn.close()
    effet = date.fromisoformat(c["date_effet"])
    due = _next_renewal(c["produit"], effet, today)
    limit = _add_months(due, -notice_months)
    out = {"contrat_id": c["contrat_id"], "produit": c["produit"], "date_du_jour": today.isoformat(),
           "prochaine_echeance": due.isoformat(), "preavis_applique_mois": notice_months,
           "date_limite_envoi": limit.isoformat(), "encore_possible": today <= limit,
           "contrat_de_plus_d_un_an": today >= _add_months(effet, 12)}
    if today > limit:
        following = _next_renewal(c["produit"], effet, due)
        out["echeance_suivante"] = following.isoformat()
        out["date_limite_echeance_suivante"] = _add_months(following, -notice_months).isoformat()
    out["avertissement"] = NOTICE
    return out


# --------------------------------------------------------------------------- 5. portefeuille

def list_contracts(product: Optional[str] = None) -> Dict[str, Any]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT contrat_id, prenom || ' ' || nom AS client, produit, formule, statut FROM contrats "
            "JOIN clients USING (client_id) WHERE ? IS NULL OR produit = ? ORDER BY contrat_id",
            (product, (product or "").upper())).fetchall()
        return {"nombre": len(rows), "contrats": [" | ".join(r) for r in rows], "avertissement": NOTICE}
    finally:
        conn.close()
