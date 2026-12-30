"""
Serveur MCP (Model Context Protocol) exposant l'outil métier Tendanz.

Lancement :  python tools/mcp_server.py            (transport stdio)

L'agent se connecte à ce serveur comme à n'importe quel serveur MCP et découvre
les outils via `tools/list` :
  - get_contract          : dossier d'un contrat (garanties, franchise, sinistres)
  - young_driver_status   : éligibilité « jeune conducteur » des conducteurs déclarés
  - estimate_claim        : estimation d'indemnisation (franchise, vétusté, plafond)
  - list_contracts        : liste des contrats (aide à la découverte)
"""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from tools.business import (  # noqa: E402
    estimate_claim as _estimate_claim,
    get_contract as _get_contract,
    list_contracts as _list_contracts,
    young_driver_status as _young_driver_status,
)

server = MCPServer(
    name="tendanz-business-tools",
    instructions=(
        "Outils métier assurance de Tendanz (données synthétiques). "
        "Ils complètent les Conditions Générales : portefeuille, franchise du contrat, "
        "éligibilité jeune conducteur et estimation d'indemnisation."
    ),
)


@server.tool()
def get_contract(contract_id: Optional[str] = None, client_name: Optional[str] = None) -> str:
    """Dossier d'un contrat d'assurance : garanties souscrites, franchise, plafond, sinistres, conducteurs.

    Args:
        contract_id: identifiant du contrat, ex. "CT00021".
        client_name: nom (ou prénom) du client, ex. "Marchand".
    """
    return json.dumps(_get_contract(contract_id=contract_id, client_name=client_name), ensure_ascii=False)


@server.tool()
def young_driver_status(contract_id: str, driver_name: Optional[str] = None) -> str:
    """Éligibilité « jeune conducteur » des conducteurs déclarés sur un contrat automobile.

    Args:
        contract_id: identifiant du contrat, ex. "CT00031".
        driver_name: nom du conducteur à isoler (optionnel).
    """
    return json.dumps(_young_driver_status(contract_id, driver_name), ensure_ascii=False)


@server.tool()
def estimate_claim(
    contract_id: str,
    damage_type: str,
    amount: float,
    vehicle_age_years: float = 0.0,
    driver_young: Optional[bool] = None,
    delay_days: Optional[int] = None,
) -> str:
    """Estimation d'indemnisation pour un sinistre : franchise, vétusté, plafond, alertes.

    Args:
        contract_id: identifiant du contrat.
        damage_type: type de dommage, ex. "bris de glace", "dégâts des eaux", "collision".
        amount: montant du dommage en euros.
        vehicle_age_years: âge du bien (années) pour l'abattement de vétusté.
        driver_young: True si le conducteur est jeune conducteur (majore la franchise).
        delay_days: nombre de jours entre le sinistre et sa déclaration.
    """
    return json.dumps(
        _estimate_claim(contract_id, damage_type, amount, vehicle_age_years, driver_young, delay_days),
        ensure_ascii=False,
    )


@server.tool()
def list_contracts(limit: int = 25) -> str:
    """Liste les contrats disponibles dans le portefeuille synthétique."""
    return json.dumps(_list_contracts(limit), ensure_ascii=False)


if __name__ == "__main__":
    server.run()  # stdio par défaut
