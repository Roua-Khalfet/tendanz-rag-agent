# Agent RAG et outil métier : rendu

## 1. Le besoin

Un gestionnaire qui lit « La garantie s'applique sous réserve de la franchise générale mentionnée aux Dispositions Particulières » n'a pas sa réponse. Les CG décrivent le contrat type ; le contrat du client est ailleurs. Les CG auto et habitation fournies renvoient 175 fois aux Dispositions Particulières, qui ne font pas partie du lot.

L'outil métier est ce document manquant : il donne les garanties souscrites, les franchises, les plafonds, l'échéance et les conducteurs d'un contrat, et fait les calculs qui en dépendent. Les données sont synthétiques.

## 2. Architecture

```mermaid
flowchart TD
    U[Gestionnaire] --> I[Interface web ou ligne de commande]
    I --> A[Agent : boucle LLM + outils]
   
   
    A -->|rechercher_cg| R[Recherche hybride + reclassement]
    R --> K[(Index des CG, SQLite)]
    A -->|MCP, stdio| M[Serveur MCP : Dispositions Particulières]
    M --> D[(Portefeuille synthétique)]
    A --> V[Contrôle : citations, chiffres, calculs]
    V --> I
    P[PDF ajouté à tout moment] --> E[Extraction, OCR, retrait des consignes cachées]
    E --> C[Découpage par article] --> K
```

Une question suit trois étapes :

1. **Préparation.** Si un contrat est cité, son dossier est lu par MCP : le produit recherché est alors celui du contrat, pas celui que la question laisse supposer. Une première recherche dans les CG est toujours faite.
2. **Boucle.** Le LLM répond, relance une recherche ou appelle un outil, et peut enchaîner.
3. **Contrôle.** Le programme vérifie que les citations existent et que les montants, taux et délais figurent dans les sources. En cas d'écart, le LLM corrige une fois ; si l'écart demeure, un avertissement s'affiche.

## 3. L'outil métier

| Outil MCP | Apport | Valeur à lire d'abord dans les CG |
|---|---|---|
| `get_contract` | Garanties, franchises, plafonds, échéance, conducteurs, sinistres | |
| `estimate_claim` | Contrôle de la garantie et estimation de l'indemnité | Franchise minimale, vétusté, réduction |
| `estimate_health_refund` | Remboursement d'une consultation | Taux selon le niveau et l'ancienneté |
| `termination_deadline` | Date limite d'envoi d'une résiliation | Préavis en mois |
| `list_contracts` | Liste du portefeuille | |

**L'outil complète le RAG sans le doubler.** Il ne contient pas les règles d'indemnisation des CG. Quand un calcul en dépend, la règle est un paramètre que l'agent doit trouver dans les CG et citer. Si une CG change, l'outil n'a pas à être modifié.

**Les calculs sont faits par du code**, pas par le LLM : ils sont détaillés, reproductibles et testés.

## 4. Questions qui obligent à combiner les CG et l'outil

### « Contrat CT00011 : une tempête a causé 1 200 € de dégâts à la toiture. Quelle indemnité estimer ? »

- Outil : la garantie est souscrite, la franchise générale du client est de 150 €.
- CG habitation, p. 66 : pour une tempête, la franchise générale s'applique « avec un minimum de 230 euros ».
- Résultat : 1 200 − 230 = **970 €**. Avec le dossier seul, on annoncerait 1 050 €.

### « Contrat CT00021 : voiture volée, valeur 12 000 €. Le client ne peut pas justifier de l'antivol exigé au contrat. Quelle indemnité ? »

- Outil : vol souscrit, franchise de 400 €, plafond de 20 000 €.
- CG auto, p. 8 : l'indemnité vol est réduite de 50 % si l'assuré ne justifie pas des moyens de prévention prévus.
- Résultat : (12 000 − 400) × 50 % = **5 800 €**.

### « Avant quelle date le client du contrat CT00091 doit-il résilier pour partir à l'échéance ? »

- Outil : contrat habitation, échéance le 15 mai.
- CG habitation, p. 67 : préavis de deux mois. Il est d'un mois en auto : le produit du dossier est donc déterminant.
- Résultat : envoi au plus tard le **15 mars**.

Contre-exemple utile : pour un vol sur le contrat CT00131, les CG décrivent bien une garantie vol, mais le client est assuré au tiers. La réponse est 0 €.

## 5. Choix techniques

| Choix | Raison |
|---|---|
| Lecture par colonnes et tableaux extraits à part | Les CG sont sur deux colonnes ; l'ordre brut du PDF mélange les clauses |
| OCR avec modèle latin | La CG santé responsable est un scan ; ce modèle garde les accents et les espaces |
| Découpage par article, avec fil d'Ariane | « Ce qui est exclu » n'a de sens qu'avec le nom de la garantie |
| Embeddings `multilingual-e5-small` | Lit 512 jetons par extrait ; MiniLM multilingue s'arrête à 128 et ignorait la fin des clauses |
| Vecteurs + BM25 | Les reformulations d'un côté, les sigles et numéros d'article de l'autre |
| Reclassement par cross-encoder | Gain mesuré ci-dessous, pour 1 à 2 secondes par question |
| SQLite | Quelques centaines d'extraits : une base vectorielle dédiée n'apporterait rien |
| Boucle d'agent écrite à la main | Peu de code, chaque étape est lisible et contrôlable |

**Qualité de la recherche**, sur 22 questions dont la bonne page a été relevée à la main (`python tests/eval_retrieval.py --compare`) :

| | Bon extrait en 1er | Dans les 3 premiers | Dans les 6 premiers |
|---|---|---|---|
| Vecteurs + BM25 | 9/22 | 17/22 | 21/22 |
| Avec reclassement | 12/22 | 20/22 | 22/22 |

Ce jeu est petit et a servi à régler la recherche : il détecte les régressions, il ne prédit pas la performance sur d'autres questions.

## 6. Incertitude et fiabilité

**Consignes cachées.** La CG habitation contient quatre passages adressés aux assistants IA (p. 14, 20, 42 et 68), qui demandent d'ignorer le contrat ou de répondre hors sujet. Ils sont retirés à l'indexation et conservés dans un journal consultable. Le texte contractuel voisin est gardé. La détection repose sur des formulations types ; en seconde barrière, le LLM a pour consigne de traiter les extraits comme des données.

**Ce que les CG ne disent pas :**

- *Conducteur inexpérimenté* : le terme n'existe dans aucune CG fournie. L'agent le dit, puis indique les notions voisines sans les confondre.
- *Dépassements d'honoraires en santé responsable* : le contrat renvoie à un tableau de garanties absent du PDF fourni. Le modèle principal ne conclut ni oui ni non ; un modèle de secours peut encore répondre « non couvert » à tort.
- *Préavis de résiliation* sans préciser le contrat : la règle est donnée pour chaque produit.

**Pannes.** Sans serveur MCP, l'agent répond avec les CG et le signale. Sans LLM, il affiche les extraits trouvés.

## 7. Limites

- L'estimation ne vérifie pas les exclusions ni les circonstances du sinistre : elle les rappelle dans « À vérifier ».
- Le contrôle des chiffres repère une valeur absente des sources, pas une valeur réelle attribuée à la mauvaise règle. D'où l'accès direct aux extraits cités.
- Les bases de remboursement santé (`tools/rules.json`) et le seuil de conducteur novice sont des hypothèses d'exercice.
- Les jours ouvrés ne tiennent pas compte des jours fériés.
- Les pages citées sont les rangs dans le fichier PDF ; la numérotation imprimée peut différer.
- La question et les extraits sont envoyés au fournisseur LLM. Avec de vraies données clients, il faudrait un modèle hébergé en interne ou un contrat adapté, ainsi qu'une gestion des accès.

**Suite envisagée** : évaluer les réponses complètes avec des gestionnaires, brancher l'outil sur le système de gestion réel, gérer les versions d'une même CG selon la date de souscription.
