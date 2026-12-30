# Tendanz — Agent RAG sur les Conditions Générales d'assurance

Agent d'Intelligence Artificielle Générative qui **interroge les Conditions Générales (CG) en langage
naturel** et **complète ses réponses par un outil métier exposé via un serveur MCP** (Model Context
Protocol). Study case « IA Générative · RAG · MCP · Assurance ».

> Outil d'aide à la décision : l'agent ne prend jamais de décision d'indemnisation.

---

## Ce que fait le projet

| Brique | Ce qu'elle apporte |
|---|---|
| **Ingestion** | PDF natifs (PyMuPDF) et **PDF scannés** (OCR RapidOCR, découpage en colonnes) ; nettoyage des en-têtes/pieds, recollage des césures |
| **Indexation** | Découpage **structurel** (articles, sections numérotées, tableaux) → extraits qui gardent l'article et sa franchise ensemble |
| **Recherche** | Hybride : vecteurs (MiniLM multilingue, CPU) + BM25 + **couverture lexicale** des termes métier |
| **Agent** | Détection du produit, recherche filtrée, appels d'outils MCP, réponse **citée [n]**, ligne « Prudence » |
| **Outil métier (MCP)** | Serveur stdio `tools/mcp_server.py` : `get_contract`, `young_driver_status`, `estimate_claim`, `list_contracts` sur un portefeuille **synthétique** |
| **Ajout à chaud** | Un PDF déposé dans l'interface devient interrogeable immédiatement, sans redémarrage ni modification de code |
| **Garde-fous** | Détection et neutralisation des instructions cachées dans les documents, refus hors périmètre, mode dégradé si MCP/LLM indisponible |

---

## Démarrage rapide

```bash
# 1. Environnement
python -m venv .venv && .venv\Scripts\activate        # Windows
python -m pip install -r requirements.txt

# 2. Configuration (voir « Clé LLM » ci-dessous)
copy .env.example .env

# 3. Données synthétiques de l'outil métier
python tools/seed_data.py

# 4. Indexer les CG fournies (Data/*.pdf -> storage/kb.sqlite)
python cli.py init

# 5. Interroger
python cli.py ask "Le bris de glace est-il couvert par le contrat habitation ?"
python cli.py chat          # boucle interactive
streamlit run app.py        # interface web (upload de PDF, sources, appels MCP)
```

### Clé LLM

L'agent appelle une API **compatible OpenAI**. La clé est lue dans `.env` (jamais commité) ou dans
l'environnement, dans cet ordre :

| Variable | Rôle | Défaut |
|---|---|---|
| `LLM_API_KEY` | clé du fournisseur principal | — |
| `LLM_BASE_URL` | point d'entrée de l'API | `https://routellm.abacus.ai/v1` |
| `LLM_MODEL` | modèle de génération et de tool calling | `deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| `LLM_FALLBACK_API_KEY` | clé du fournisseur **de secours** | — |
| `LLM_FALLBACK_BASE_URL` | point d'entrée du secours | — |
| `LLM_FALLBACK_MODEL` | modèle du secours | — |
| `LLM_FALLBACK_REASONING` | effort de raisonnement du secours (`low`/`medium`/`high`) | — |
| `LLM_FALLBACK_MAX_TOKENS` | plancher de jetons par appel pour le secours | — |
| `TENDANZ_STORAGE` | dossier de l'index | `storage` |

**Bascule automatique.** L'agent appelle d'abord le fournisseur principal ; si la clé manque, si
l'API répond 4xx/5xx ou si le réseau échoue, il **rejoue la même requête sur le fournisseur de
secours** et continue la conversation sans erreur visible. Le secours est donc un simple repli,
jamais une dépendance : sans lui, le comportement reste celui d'avant.

> Un modèle de raisonnement (gpt-oss, qwen3…) consomme ses jetons dans un champ `reasoning`
> distinct de `content` : avec un `max_tokens` faible, la réponse revient **vide**. D'où
> `LLM_FALLBACK_REASONING=low` et `LLM_FALLBACK_MAX_TOKENS=1500` dans le `.env` fourni.

Sans aucune clé, l'agent s'arrête proprement avec un message explicite. `python cli.py config`
affiche la configuration active **sans jamais montrer la clé** (deux caractères puis `***`).

---

## Utilisation

### CLI

```bash
python cli.py init                       # indexe tous les PDF de Data/
python cli.py add Data/CG2SR.pdf --product SR --title "CG Santé Responsable"
python cli.py docs                       # documents indexés + statistiques
python cli.py ask "Quel est le préavis de résiliation du contrat auto ?"
python cli.py chat                       # boucle interactive
python cli.py config                     # configuration active (sans secret)
```

### Interface Streamlit

`streamlit run app.py` ouvre l'interface : question, exemples, réponse citée, extraits sources
dépliables, appels d'outils MCP, ajout d'une CG par dépôt de PDF.

### Ajouter une CG

Depuis l'interface (bouton « Indexer le PDF ») ou en ligne de commande
(`python cli.py add <fichier> --product MRH`). Le document est extrait, découpé, vectorisé et
inséré dans l'index : la question suivante le voit, sans redémarrage.

---

## Architecture

```
Question → Interface (Streamlit / CLI)
              │
              ▼
        Agent RAG (tendanz_rag/agent.py)
          1. détection du produit visé
          2. recherche hybride dans les CG
          3. appels d'outils via MCP (stdio)
          4. génération sourcée + citations [n]
              │                        │
              ▼                        ▼
   Base de connaissances        Serveur MCP (tools/mcp_server.py)
   (tendanz_rag/store.py)        get_contract · young_driver_status
   chunks + vecteurs + BM25      estimate_claim · list_contracts
   SQLite storage/kb.sqlite              │
              ▲                           ▼
   Ingestion (ingest.py, tables.py,   Portefeuille synthétique
   chunker.py)                         tools/synthetic_data.sqlite
              ▲                        + tools/rules.json
   Data/*.pdf  +  PDF déposé à chaud
```

Détail des choix techniques et exemples métier : **[RENDU.md](RENDU.md)**.

---

## Structure du dépôt

```
Tendanz/
├── app.py                      Interface Streamlit
├── cli.py                      CLI (init, add, docs, config, ask, chat)
├── RENDU.md                    Rendu écrit : architecture, intérêt métier, exemples
├── requirements.txt
├── .env.example                Modèle de configuration (à copier en .env)
├── tendanz_rag/
│   ├── config.py               Chargement du .env, lecture de la configuration
│   ├── ingest.py               Extraction PDF + OCR
│   ├── tables.py               Extraction des tableaux (franchises, plafonds)
│   ├── chunker.py              Découpage structurel
│   ├── store.py                Index, embeddings, BM25, recherche hybride
│   ├── llm.py                  Client LLM compatible OpenAI
│   ├── mcp_client.py           Client MCP (découverte + appels)
│   ├── guardrails.py           Neutralisation des injections de prompt
│   └── agent.py                Agent RAG + orchestration des outils
├── tools/
│   ├── seed_data.py            Génère les données synthétiques
│   ├── business.py             Logique métier (contrats, indemnisation)
│   ├── mcp_server.py           Serveur MCP (stdio)
│   ├── rules.json              Règles de calcul (hypothèses d'exercice)
│   └── synthetic_data.sqlite   Portefeuille synthétique (24 contrats)
├── Data/                       CG fournies (PDF)
└── storage/kb.sqlite           Index des CG (généré, non versionné)
```

---

## Données

- **CG** : `Data/CG1SNR.pdf` (santé non responsable), `Data/CG2SR.pdf` (santé responsable, PDF
  **scanné** → OCR), `Data/CG3auto.pdf` (automobile), `Data/CG4MRH.pdf` (multirisque habitation).
- **Portefeuille** : 100 % synthétique, généré par `tools/seed_data.py` — 24 clients, 24 contrats,
  25 sinistres. Aucune donnée réelle.
- **Règles de calcul** : `tools/rules.json`, explicites et **non contractuelles** (hypothèses
  d'exercice : seuil jeune conducteur, majoration de franchise, vétusté, délai de déclaration).

---

## Limites connues

- L'OCR d'un PDF scanné prend ~25 s par page (RapidOCR, CPU) : le premier ajout d'une CG scannée est
  lent, les suivants sont instantanés.
- Les tableaux sont reconstruits par heuristique (`find_tables` + lignes « libellé → valeur ») ;
  les mises en page très irrégulières peuvent être linéarisées.
- L'estimation d'indemnisation est une **aide** : franchise, vétusté et plafond viennent du contrat
  synthétique et de `rules.json`, pas d'un moteur de liquidation.
- La réponse est générée par un LLM : elle peut se tromper. Les citations `[n]` et les extraits
  sources affichés permettent de vérifier chaque affirmation.
