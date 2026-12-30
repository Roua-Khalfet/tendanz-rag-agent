# Agent RAG sur les Conditions Générales d'assurance

L'agent répond en langage naturel à partir des Conditions Générales (CG), en citant la page, et complète avec un outil métier exposé par un serveur MCP : les Dispositions Particulières du client (garanties souscrites, franchises, échéance) et les calculs associés.

C'est un outil d'aide : il ne décide jamais d'une indemnisation. Les choix techniques, l'intérêt métier et les exemples commentés sont dans [RENDU.md](RENDU.md) ; le fonctionnement détaillé et les technologies, dans [ARCHITECTURE.md](ARCHITECTURE.md).

## Installation

Python 3.10 ou plus. Au premier lancement, environ 1 Go de modèles est téléchargé (embeddings, reclassement, OCR).

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux / macOS : source .venv/bin/activate
python -m pip install -r requirements.txt

copy .env.example .env              # Linux / macOS : cp ; puis renseigner LLM_API_KEY
python cli.py init                  # indexe Data/*.pdf (quelques minutes, une seule fois)
```

Le LLM peut être tout service compatible OpenAI. La configuration par défaut vise Groq, dont l'offre gratuite suffit pour une démonstration. `python cli.py config` affiche la configuration sans la clé.

Le portefeuille synthétique est fourni (`tools/synthetic_data.sqlite`). Pour le régénérer : `python tools/seed_data.py`.

## Utilisation

**Interface web** : `streamlit run app.py`. Conversation, sources et appels d'outils dépliables, ajout et retrait de CG dans la barre latérale.

**Ligne de commande** :

```bash
python cli.py ask "Le bris de glace est-il couvert par le contrat habitation ?"
python cli.py chat                          # conversation avec questions de suivi
python cli.py add nouvelle_cg.pdf           # produit détecté, ou --product MRH
python cli.py docs                          # documents indexés
python cli.py alerts                        # consignes cachées retirées des PDF
python cli.py remove <doc_id>
```

Une CG ajoutée, par l'interface ou par la ligne de commande, est interrogeable dès la question suivante, sans redémarrage. Un PDF scanné passe automatiquement par l'OCR.

**Contrats utiles pour tester l'outil métier** :

| Contrat | Situation |
|---|---|
| CT00011 | Habitation, toutes garanties, franchise générale de 150 € |
| CT00021 | Auto, tiers étendu (vol et bris des glaces) |
| CT00031 | Auto, tous risques, avec une conductrice novice |
| CT00061 | Santé non responsable, niveau AS 3 |
| CT00071 | Habitation, bris des glaces non souscrit |
| CT00081 | Auto, contrat suspendu |
| CT00091 | Habitation, échéance le 15 mai |
| CT00131 | Auto, au tiers : vol non souscrit |
| CT00151 | Santé responsable, échéance le 1er janvier |

## Vérifier

```bash
python -m unittest discover -s tests        # hors ligne, sans clé LLM
python tests/eval_retrieval.py --compare    # qualité de la recherche sur 22 questions
```

## Organisation du code

| Fichier | Rôle |
|---|---|
| `app.py`, `cli.py` | Interface web et ligne de commande |
| `tendanz_rag/ingest.py`, `tables.py` | PDF vers texte ordonné (colonnes, OCR) et tableaux |
| `tendanz_rag/guardrails.py` | Retrait des consignes cachées dans les documents |
| `tendanz_rag/chunker.py` | Découpage par article, avec fil d'Ariane et page |
| `tendanz_rag/store.py` | Index SQLite et recherche hybride |
| `tendanz_rag/agent.py` | Boucle d'outils et contrôle des réponses |
| `tendanz_rag/llm.py`, `mcp_client.py` | Clients LLM et MCP |
| `tools/mcp_server.py`, `business.py` | Serveur MCP et logique métier |
| `tools/seed_data.py`, `rules.json` | Données synthétiques et hypothèses de calcul |

## En cas de problème

- **« quota atteint (429) »** : l'agent attend ou passe au modèle de secours (`LLM_FALLBACK_MODEL`). L'offre gratuite de Groq limite aussi le nombre de requêtes par jour et par modèle.
- **« Outil métier indisponible »** : vérifier que `python tools/mcp_server.py` démarre sans erreur.
- **Repartir d'un index vide** : supprimer `storage/kb.sqlite` puis relancer `python cli.py init`.
