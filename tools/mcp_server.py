"""
Serveur MCP de l'outil métier (transport stdio) : python tools/mcp_server.py

Les descriptions ci-dessous sont lues par le LLM via `tools/list` : elles disent quand
appeler l'outil et quels paramètres doivent d'abord être lus dans les CG.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Annotated, Any, Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from pydantic import Field  # noqa: E402

from tools import business  # noqa: E402

server = MCPServer(
    name="tendanz-dispositions-particulieres",
    instructions="Dispositions Particulières et calculs par contrat (données synthétiques). Complète les CG.")

ContractId = Annotated[str, Field(description="Identifiant du contrat, ex. CT00021")]


def _run(fn: Callable[..., dict], *args: Any, **kwargs: Any) -> str:
    """Erreur métier -> message exploitable par le LLM, plutôt qu'une exception opaque."""
    try:
        res = fn(*args, **kwargs)
    except (ValueError, FileNotFoundError) as exc:
        res = {"erreur": str(exc)}
    return json.dumps(res, ensure_ascii=False)


@server.tool()
def get_contract(
    contract_id: Annotated[Optional[str], Field(description="Identifiant, ex. CT00021")] = None,
    client_name: Annotated[Optional[str], Field(description="Nom du client si l'identifiant est inconnu")] = None,
) -> str:
    """Dispositions Particulières d'un contrat : garanties souscrites, franchises, plafonds, niveau santé, année
    d'adhésion, échéance, conducteurs (novice ou non), sinistres passés."""
    return _run(business.get_contract, contract_id, client_name)


@server.tool()
def estimate_claim(
    contract_id: ContractId,
    guarantee: Annotated[str, Field(description="Garantie, ex. Bris des glaces, Vol, Dégâts des eaux, Tempête")],
    damage_amount: Annotated[float, Field(description="Montant du dommage en euros")],
    claim_date: Annotated[Optional[str], Field(description="Date du sinistre AAAA-MM-JJ, si connue")] = None,
    declaration_date: Annotated[Optional[str], Field(description="Date de déclaration AAAA-MM-JJ, si connue")] = None,
    novice_driver: Annotated[bool, Field(description="True si un conducteur novice conduisait")] = False,
    minimum_franchise: Annotated[float, Field(description="Franchise minimale en euros LUE DANS LES CG, sinon 0")] = 0.0,
    wear_rate_pct: Annotated[float, Field(description="Taux de vétusté en % LU DANS LES CG ou fixé par expert, sinon 0")] = 0.0,
    reduction_pct: Annotated[float, Field(description="Réduction d'indemnité en % LUE DANS LES CG, sinon 0")] = 0.0,
) -> str:
    """Sinistre auto ou habitation : vérifie que la garantie est souscrite et estime l'indemnité (vétusté, franchise,
    plafond, réduction). Lire d'abord dans les CG les règles propres à ce sinistre et les passer en paramètres."""
    return _run(business.estimate_claim, contract_id, guarantee, damage_amount, claim_date, declaration_date,
                novice_driver, minimum_franchise, wear_rate_pct, reduction_pct)


@server.tool()
def estimate_health_refund(
    contract_id: ContractId,
    act: Annotated[str, Field(description="« consultation généraliste » ou « consultation spécialiste »")],
    expense: Annotated[float, Field(description="Montant payé en euros")],
    rate_pct: Annotated[float, Field(description="Taux de garantie en % LU DANS LE TABLEAU DES CG pour le niveau et "
                                                 "l'année d'adhésion du contrat")],
    other_refunds: Annotated[float, Field(description="Déjà remboursé par une autre complémentaire, en euros")] = 0.0,
) -> str:
    """Remboursement d'une consultation pour un contrat santé (SR ou SNR). Appeler d'abord get_contract pour connaître
    le niveau et l'année d'adhésion, puis lire le taux dans les CG. Ne pas appeler si les CG ne donnent pas le taux."""
    return _run(business.estimate_health_refund, contract_id, act, expense, rate_pct, other_refunds)


@server.tool()
def termination_deadline(
    contract_id: ContractId,
    notice_months: Annotated[int, Field(description="Préavis en mois LU DANS LES CG du produit concerné")],
) -> str:
    """Date limite d'envoi pour résilier un contrat à sa prochaine échéance."""
    return _run(business.termination_deadline, contract_id, notice_months)


@server.tool()
def list_contracts(
    product: Annotated[Optional[str], Field(description="AUTO, MRH, SR ou SNR ; vide = tous")] = None,
) -> str:
    """Liste les contrats du portefeuille (identifiant, client, produit, formule, statut)."""
    return _run(business.list_contracts, product)


if __name__ == "__main__":
    server.run()
