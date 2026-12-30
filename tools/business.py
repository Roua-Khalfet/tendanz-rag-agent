"""
Outils métier « dossier contrat & indemnisation » — logique pure (sans MCP).

Ce que ces outils apportent et que les CG ne contiennent pas :
  * les données du portefeuille (contrat, garanties souscrites, franchise, sinistres) ;
  * un calcul d'indemnisation (application de la franchise, vétusté, plafond) ;
  * l'éligibilité « jeune conducteur » d'un conducteur déclaré.

Données 100 % synthétiques (tools/synthetic_data.sqlite, générées par seed_data.py).
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import date
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("TENDANZ_BUSINESS_DB", os.path.join(HERE, "synthetic_data.sqlite"))
RULES_PATH = os.environ.get("TENDANZ_BUSINESS_RULES", os.path.join(HERE, "rules.json"))

_DISCLAIMER = (
    "Données synthétiques (portefeuille de démonstration). Résultat d'aide à la décision, "
    "non contractuel : les CG du contrat prévalent."
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _rules() -> dict:
    try:
        with open(RULES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _today() -> date:
    return date.today()


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. Consultation d'un contrat
# ---------------------------------------------------------------------------

def get_contract(contract_id: Optional[str] = None, client_name: Optional[str] = None) -> Dict[str, Any]:
    """Retourne le contrat, ses garanties, ses conducteurs et ses sinistres."""
    if not contract_id and not client_name:
        return {"error": "Indiquez un identifiant de contrat (ex. CT00021) ou un nom de client."}
    conn = _connect()
    try:
        if contract_id:
            rows = conn.execute("SELECT * FROM contrats WHERE UPPER(contrat_id)=UPPER(?)", (contract_id.strip(),)).fetchall()
        else:
            like = f"%{client_name.strip().lower()}%"
            rows = conn.execute(
                "SELECT c.* FROM contrats c JOIN clients cl ON cl.client_id=c.client_id "
                "WHERE lower(cl.nom) LIKE ? OR lower(cl.prenom) LIKE ?",
                (like, like),
            ).fetchall()
        if not rows:
            return {"error": "Aucun contrat trouvé pour cette recherche.", "recherche": contract_id or client_name}
        out = []
        for r in rows:
            client = conn.execute("SELECT * FROM clients WHERE client_id=?", (r["client_id"],)).fetchone()
            conducteurs = [dict(x) for x in conn.execute(
                "SELECT * FROM conducteurs WHERE contrat_id=?", (r["contrat_id"],)).fetchall()]
            sinistres = [dict(x) for x in conn.execute(
                "SELECT * FROM sinistres WHERE contrat_id=? ORDER BY date_sinistre DESC", (r["contrat_id"],)).fetchall()]
            out.append({
                "contrat_id": r["contrat_id"],
                "produit": r["produit"],
                "formule": r["formule"],
                "date_effet": r["date_effet"],
                "prime_annuelle_eur": r["prime_annuelle"],
                "franchise_eur": r["franchise"],
                "plafond_eur": r["plafond"],
                "garanties_souscrites": [g for g in (r["garanties"] or "").split(",") if g],
                "option_bris_glace": bool(r["option_bris_glace"]),
                "client": {
                    "client_id": client["client_id"], "nom": client["nom"], "prenom": client["prenom"],
                    "ville": client["ville"], "anciennete_annees": client["anciennete_annees"],
                    "nb_sinistres_3ans": client["nb_sinistres_3ans"],
                } if client else None,
                "conducteurs": conducteurs,
                "sinistres": sinistres,
            })
        return {"contrats": out, "disclaimer": _DISCLAIMER}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. Éligibilité jeune conducteur
# ---------------------------------------------------------------------------

def young_driver_status(contract_id: str, driver_name: Optional[str] = None) -> Dict[str, Any]:
    """Indique, pour chaque conducteur déclaré, s'il est « jeune conducteur » (permis < N ans)."""
    rules = _rules()
    seuil = int(rules.get("seuil_jeune_conducteur_annees_permis", 3))
    conn = _connect()
    try:
        rows = conn.execute("SELECT * FROM conducteurs WHERE UPPER(contrat_id)=UPPER(?)", (contract_id.strip(),)).fetchall()
        if not rows:
            return {"error": f"Aucun conducteur déclaré pour le contrat {contract_id}."}
        client = conn.execute(
            "SELECT cl.nom, cl.prenom FROM contrats c JOIN clients cl ON cl.client_id=c.client_id "
            "WHERE UPPER(c.contrat_id)=UPPER(?)", (contract_id.strip(),)).fetchone()
        res = []
        for r in rows:
            d = _parse_date(r["date_permis"])
            annees = round((_today() - d).days / 365.25, 1) if d else None
            jeune = bool(annees is not None and annees < seuil)
            nom = f"{client['prenom']} {client['nom']}" if client else ""
            res.append({
                "conducteur": nom,
                "lien": r["lien"],
                "conducteur_principal": bool(r["conducteur_principal"]),
                "date_permis": r["date_permis"],
                "anciennete_permis_annees": annees,
                "jeune_conducteur": jeune,
                "seuil_annees": seuil,
                "franchise_applicable_eur": (
                    rules.get("franchise_type_auto_jeune_conducteur") if jeune else rules.get("franchise_type_auto")
                ),
            })
        return {
            "contrat_id": contract_id,
            "conducteurs": res,
            "regle": f"jeune conducteur = permis de moins de {seuil} ans (hypothèse d'exercice)",
            "disclaimer": _DISCLAIMER,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. Estimation d'indemnisation
# ---------------------------------------------------------------------------

def estimate_claim(contract_id: str, damage_type: str, amount: float,
                   vehicle_age_years: float = 0.0, driver_young: Optional[bool] = None,
                   delay_days: Optional[int] = None) -> Dict[str, Any]:
    """Estime l'indemnité : montant - franchise (+ majoration jeune conducteur) - vétusté, plafonné.

    - franchise : celle du contrat ; majorée si jeune conducteur (règle d'exercice) ;
    - vétusté : décote de X %/an plafonnée (uniquement si vehicle_age_years > 0) ;
    - plafond : plafond de garantie du contrat ;
    - délai : alerte si déclaration au-delà du délai réglementaire du contrat.
    """
    rules = _rules()
    conn = _connect()
    try:
        r = conn.execute("SELECT * FROM contrats WHERE UPPER(contrat_id)=UPPER(?)", (contract_id.strip(),)).fetchone()
        if not r:
            return {"error": f"Contrat {contract_id} introuvable."}
        garanties = [g.strip() for g in (r["garanties"] or "").split(",") if g.strip()]
        dt = (damage_type or "").strip().lower()

        # la garantie est-elle souscrite ?
        couvert = any(dt in g.lower() or g.lower() in dt for g in garanties) if dt else None
        if dt in ("collision", "tous risques", "accident") and "tous risques" in garanties:
            couvert = True

        montant = float(amount)
        franchise = float(r["franchise"] or 0)
        notes: List[str] = []

        if driver_young:
            fj = float(rules.get("franchise_type_auto_jeune_conducteur", franchise))
            if fj > franchise:
                notes.append(f"Franchise majorée jeune conducteur : {franchise:.2f} → {fj:.2f} € (règle d'exercice).")
                franchise = fj

        vetuste = 0.0
        if vehicle_age_years and vehicle_age_years > 0:
            taux = min(rules.get("vetuste_plafond", 0.40),
                       rules.get("vetuste_par_annee", 0.05) * float(vehicle_age_years))
            vetuste = round(montant * taux, 2)
            notes.append(f"Vétusté appliquée : {taux * 100:.0f} % ({vetuste:.2f} €).")

        apres_franchise = max(0.0, montant - franchise - vetuste)
        plafond = float(r["plafond"] or 0)
        indemnite = min(apres_franchise, plafond) if plafond else apres_franchise
        if plafond and apres_franchise > plafond:
            notes.append(f"Écrêtement au plafond de garantie ({plafond:.2f} €).")

        alerte_delai = None
        if delay_days is not None and delay_days > int(rules.get("delai_declaration_jours", 5)):
            alerte_delai = (f"Déclaration {delay_days} jours après le sinistre : au-delà du délai de "
                            f"{rules.get('delai_declaration_jours', 5)} jours prévu par les CG.")

        return {
            "contrat_id": r["contrat_id"],
            "produit": r["produit"],
            "type_dommage": damage_type,
            "garantie_souscrite": couvert,
            "garanties_du_contrat": garanties,
            "montant_dommage_eur": round(montant, 2),
            "franchise_eur": round(franchise, 2),
            "vetuste_eur": vetuste,
            "plafond_eur": plafond,
            "indemnite_estimee_eur": round(indemnite, 2),
            "reste_a_charge_eur": round(max(0.0, montant - indemnite), 2),
            "alertes": ([alerte_delai] if alerte_delai else []) + ([] if couvert else ["Garantie non trouvée dans le contrat."] if couvert is False else []),
            "hypotheses": notes,
            "regles_utilisees": {k: rules.get(k) for k in (
                "franchise_type_auto", "franchise_type_auto_jeune_conducteur",
                "seuil_jeune_conducteur_annees_permis", "vetuste_par_annee", "vetuste_plafond",
                "delai_declaration_jours")},
            "disclaimer": _DISCLAIMER,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. Liste des contrats (aide à la découverte)
# ---------------------------------------------------------------------------

def list_contracts(limit: int = 25) -> Dict[str, Any]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT c.contrat_id, c.produit, c.formule, c.date_effet, cl.nom, cl.prenom "
            "FROM contrats c LEFT JOIN clients cl ON cl.client_id=c.client_id LIMIT ?", (int(limit),)).fetchall()
        return {
            "contrats": [dict(r) for r in rows],
            "disclaimer": _DISCLAIMER,
        }
    finally:
        conn.close()
