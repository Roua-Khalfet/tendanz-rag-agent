# Architecture technique

Ce document explique comment l'agent fonctionne, avec quels composants, et pourquoi. Pour lancer le projet, voir [README.md](README.md) ; pour l'intérêt métier et les questions d'exemple, voir [RENDU.md](RENDU.md).

## 1. Vue d'ensemble

Le projet réunit deux sources d'information :

- les **Conditions Générales** (CG), documents PDF interrogés par recherche (RAG) ;
- les **Dispositions Particulières** de chaque client, absentes des CG, fournies par un outil métier via un serveur MCP.

Un agent choisit quoi consulter, rédige la réponse, puis un contrôle automatique la vérifie.

```mermaid
flowchart TD
    subgraph Interfaces
        W[app.py : Streamlit]
        C[cli.py : terminal]
    end
    W --> A
    C --> A
    A[agent.py : préparation, boucle d'outils, contrôle]
    A <-->|HTTPS, API compatible OpenAI| L[LLM : Groq]
    A -->|rechercher_cg| S[store.py : recherche hybride]
    S --> K[(storage/kb.sqlite)]
    A <-->|MCP, stdio| M[tools/mcp_server.py]
    M --> B[tools/business.py : calculs]
    B --> D[(tools/synthetic_data.sqlite)]
    P[PDF] --> I[ingest.py, tables.py] --> G[guardrails.py] --> H[chunker.py] --> S
```

Le serveur MCP est un processus séparé. L'agent n'importe pas son code : il découvre les outils au démarrage de la session (`tools/list`). Un outil ajouté au serveur devient donc utilisable sans modifier l'agent.

## 2. Technologies utilisées

| Besoin | Technologie | Où elle s'exécute |
|---|---|---|
| Langage | Python 3.12 (3.10 minimum) | Local |
| Lecture des PDF et des tableaux | PyMuPDF | Local |
| Lecture des PDF scannés (OCR) | RapidOCR, modèle latin PP-OCRv5, sur ONNX Runtime | Local |
| Embeddings | `intfloat/multilingual-e5-small`, via sentence-transformers | Local, processeur |
| Recherche par mots | BM25, écrit dans `store.py` | Local |
| Reclassement | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Local, processeur |
| Stockage | SQLite, vecteurs compris ; NumPy pour les calculs | Local |
| LLM principal | `openai/gpt-oss-120b` | **Groq, service externe** |
| LLM de secours | `qwen/qwen3.8-27b`, puis `openai/gpt-oss-20b` | **Groq, service externe** |
| Outil métier | SDK Python officiel `mcp` 2.x, transport stdio | Local |
| Interface | Streamlit | Local |
| Tests | `unittest` | Local |

Seul le LLM est externe : il reçoit la question, les extraits retenus et les résultats d'outils. Les PDF entiers et l'index restent sur le poste. La boucle d'agent est écrite directement, sans LangChain ni équivalent.

## 3. Du PDF à l'index

Ce traitement a lieu une fois par document, lors de `python cli.py init` ou d'un ajout depuis l'interface.

1. **Extraction** (`ingest.py`). Une page avec du texte est lue par PyMuPDF. Une page de moins de 100 caractères contenant une image passe par l'OCR. C'est le cas des 5 pages de la CG santé responsable.
2. **Ordre de lecture.** Les CG sont souvent sur deux colonnes. La gouttière est repérée sur chaque page, puis la colonne gauche est lue avant la droite. Sans cela, une exclusion peut être rattachée à la mauvaise garantie.
3. **Tableaux** (`tables.py`). Franchises, délais et niveaux de remboursement sont extraits ligne par ligne, chaque ligne restant lisible seule : `libellé : AS 1 = 100% ; AS 2 = 125%`. Une case vide est notée comme telle, car elle signifie souvent « non inclus ». Si moins de 85 % du texte du tableau est récupéré, il reste dans le texte courant.
4. **Nettoyage.** Les en-têtes et pieds de page sont reconnus à leur répétition.
5. **Consignes cachées** (`guardrails.py`). Les phrases adressées aux IA sont retirées et journalisées avec leur page.
6. **Découpage** (`chunker.py`). Le texte est coupé sur les titres et articles, avec 1 400 caractères au plus par extrait de texte courant. Chaque extrait garde sa page et son fil d'Ariane, par exemple `2.11 Bris des glaces > Ce qui est exclu`.
7. **Indexation** (`store.py`). Chaque extrait est vectorisé et enregistré. L'écriture se fait en une seule transaction : un document n'est jamais indexé à moitié.

| Document | Produit | Pages | Extraits |
|---|---|---|---|
| CG3auto | AUTO | 28 | 154 |
| CG4MRH | MRH (habitation) | 79 | 347 |
| CG1SNR | SNR (santé non responsable) | 25 | 153 |
| CG2SR | SR (santé responsable) | 5, par OCR | 53 |

**Ajout sans redémarrage.** L'index en mémoire est rechargé dès qu'un document change, même si l'ajout vient d'un autre processus. Un produit inconnu (animaux, voyage…) est accepté et reste toujours inclus dans la recherche.

## 4. La recherche

La recherche se fait en deux étapes.

**Présélection.** Trois scores sont combinés :

| Score | Poids | Ce qu'il apporte |
|---|---|---|
| Vecteurs | 0,55 | Retrouve une idée formulée autrement |
| BM25 | 0,25 | Retrouve les termes exacts, sigles et numéros |
| Couverture | 0,20 | Favorise un extrait qui traite toute la question |

**Reclassement.** Un cross-encoder relit la question avec chacun des 16 meilleurs extraits environ. Sa note compte pour 0,5 dans le score final. S'il est indisponible, la présélection est conservée.

Si la question ne précise pas le produit, les places sont partagées entre les CG. « Quel est le préavis ? » obtient ainsi la règle de chaque contrat.

Sur les 22 questions de référence, le bon extrait figure dans les 6 premiers 22 fois sur 22 avec le reclassement, contre 21 sans. Il est en première position 12 fois, contre 9. Ces questions ont servi au réglage : le résultat peut être plus bas sur d'autres.

## 5. Le parcours d'une question

Exemple : « Contrat CT00011 : une tempête a causé 1 200 € de dégâts à la toiture. Quelle indemnité estimer ? »

```mermaid
sequenceDiagram
    actor G as Gestionnaire
    participant A as Agent
    participant M as Serveur MCP
    participant R as Recherche CG
    participant L as LLM
    G->>A: Question
    A->>M: get_contract(CT00011)
    M-->>A: Habitation, franchise 150 €
    A->>R: Question + « tableau des franchises : tempête »
    R-->>A: Extraits, dont le minimum de 230 € (p. 66)
    A->>L: Question, dossier, extraits, outils
    L->>A: Appeler estimate_claim(1200, minimum_franchise=230)
    A->>M: estimate_claim
    M-->>A: 970 €, calcul détaillé
    A->>L: Résultat
    L-->>A: Réponse avec citations
    A->>A: Contrôle des citations, chiffres et calculs
    A-->>G: 970 €, sources et points à vérifier
```

1. **Préparation, par le code.** Un numéro de contrat cité est toujours lu, et une recherche dans les CG toujours faite. Des recherches complémentaires couvrent ce que la question sous-entend : la franchise pour une indemnité, la règle à l'échéance pour une résiliation.
2. **Boucle, par le LLM.** Il peut répondre, relancer `rechercher_cg` ou appeler un outil métier, en 5 tours au maximum et avec 14 extraits au plus.
3. **Contrôle, par le code.** Le programme vérifie :
   - que chaque citation renvoie à un extrait réel ;
   - que les montants, taux et délais figurent dans les sources ;
   - qu'un montant propre à un contrat vient bien d'un calcul de l'outil ;
   - qu'un terme absent des CG est signalé comme non défini.

En cas de problème, le LLM a droit à une correction. Pour les citations, les chiffres et les calculs, un écart restant déclenche un avertissement affiché à l'utilisateur.

Dans une conversation, les deux derniers échanges sont transmis au LLM. Une question de suivi (« Et si elle a une fuite d'eau ? ») reprend le contrat ou le produit en cours ; une question générale repart sur toutes les CG.

## 6. L'outil métier MCP

| Outil | Rôle |
|---|---|
| `get_contract` | Garanties, franchises, plafonds, échéance, conducteurs et sinistres d'un contrat |
| `estimate_claim` | Vérifie que la garantie est souscrite et estime l'indemnité |
| `estimate_health_refund` | Estime le remboursement d'une consultation |
| `termination_deadline` | Calcule la date limite d'envoi d'une résiliation |
| `list_contracts` | Liste les contrats |

**Règle de conception :** une règle qui dépend des CG (franchise minimale, réduction, taux, préavis) n'est pas inscrite dans l'outil. L'agent la lit dans les CG, la cite et la passe en paramètre.

Ordre du calcul d'un sinistre : dommage, moins vétusté, moins franchise, limité au plafond, puis réduction éventuelle.

**Données synthétiques** : 24 clients, 24 contrats, 97 garanties souscrites, 11 conducteurs et 22 sinistres, générés par `tools/seed_data.py`. Les hypothèses absentes des CG, comme les bases de remboursement et le seuil de conducteur novice, sont dans `tools/rules.json`.

## 7. Pannes et sécurité

| Situation | Comportement |
|---|---|
| Quota Groq atteint | Attente jusqu'à 12 s, sinon modèle de secours |
| Aucun LLM disponible | Affichage des extraits les plus pertinents |
| Serveur MCP arrêté | Réponse avec les CG seules et avertissement |
| Reclassement indisponible | Recherche hybride simple |
| Consigne cachée dans un PDF | Retirée à l'indexation et signalée |

- La clé API est dans `.env`, exclu de Git. Elle n'est ni affichée ni transmise au serveur MCP.
- La détection des consignes cachées repose sur des formulations types. Une tournure nouvelle peut passer ; le LLM a donc aussi pour consigne de traiter les extraits comme de simples données.
- L'application n'a ni authentification ni gestion des droits. C'est un prototype à utiliser en local avec des données synthétiques.

## 8. Limites connues

- Les modèles de secours sont moins fiables que le modèle principal. Sur les dépassements d'honoraires en santé responsable, Qwen peut conclure « non couvert » alors que les CG fournies ne permettent pas de trancher.
- Le contrôle des chiffres vérifie qu'une valeur existe dans les sources, pas qu'elle est appliquée à la bonne règle.
- L'estimation ne vérifie ni les exclusions ni les circonstances du sinistre.
- L'offre gratuite de Groq limite le nombre de requêtes par jour et par modèle. Une question peut en consommer plusieurs.

## 9. Où modifier quoi

| Pour… | Modifier |
|---|---|
| Changer de LLM | `.env` : `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY` |
| Ajouter une CG | Rien : l'ajouter dans l'interface ou avec `python cli.py add` |
| Ajouter un outil métier | `tools/business.py` et `tools/mcp_server.py` |
| Changer les consignes de l'agent | `SYSTEM_PROMPT` dans `tendanz_rag/agent.py` |
| Régler la recherche | Poids en tête de `tendanz_rag/store.py`, puis `python tests/eval_retrieval.py --compare` |
| Changer d'embeddings | `EMBED_MODEL` et `SCHEMA_VERSION` dans `store.py`, puis `python cli.py init` |
