# Agent RAG et outil métier : rendu

## Le point de départ

« La garantie s'applique sous réserve de la franchise générale mentionnée aux Dispositions Particulières. » Les CG auto et habitation fournies renvoient 175 fois à ces fameuses Dispositions Particulières, qui ne font pas partie du lot.

C'est tout le problème du gestionnaire. Les CG lui disent comment fonctionne le contrat en général, mais pas ce que *ce client-là* a souscrit, ni avec quelle franchise. Un agent qui ne lit que les CG peut répondre « oui, la tempête est couverte », mais pas « l'indemnité serait d'environ 970 € ».

J'ai donc construit l'outil métier autour de ce document manquant.

## L'outil : les Dispositions Particulières du client

L'outil donne accès à un portefeuille de 24 contrats fictifs : garanties souscrites, franchises, plafonds, échéance, conducteurs, sinistres passés. Il fait aussi les calculs qui en découlent. L'agent y accède par un serveur MCP, qui propose cinq fonctions :

| Fonction | À quoi elle sert |
|---|---|
| `get_contract` | Consulter le dossier d'un client |
| `estimate_claim` | Vérifier qu'une garantie est souscrite et estimer l'indemnité |
| `estimate_health_refund` | Estimer le remboursement d'une consultation |
| `termination_deadline` | Trouver la date limite pour résilier |
| `list_contracts` | Parcourir le portefeuille |

Pour un gestionnaire, l'intérêt est de ne plus passer d'un PDF de 79 pages au dossier du client, puis à la calculatrice.

Je me suis fixé une règle : **l'outil ne recopie aucune règle d'indemnisation des CG**. S'il faut une franchise minimale, un taux ou un préavis pour calculer, l'agent doit le lire dans les CG, le citer, puis le transmettre à l'outil. L'outil complète ainsi les CG sans les remplacer, et une nouvelle version des CG n'oblige pas à le modifier.

Les calculs sont faits par du code et non par le LLM, qui peut rater une soustraction avec beaucoup d'assurance.

## Trois questions qui ont besoin des deux

**« Contrat CT00011 : une tempête a causé 1 200 € de dégâts à la toiture. Quelle indemnité estimer ? »**

Le dossier du client indique une franchise de 150 €. On serait tenté de répondre 1 050 €. Mais les CG habitation (p. 66) imposent un minimum de 230 € pour une tempête. La bonne estimation est donc 1 200 − 230 = **970 €**.

**« Contrat CT00021 : voiture volée, valeur 12 000 €. Le client ne peut pas justifier de l'antivol exigé au contrat. Quelle indemnité ? »**

Le dossier confirme que le vol est couvert, avec 400 € de franchise. Les CG auto (p. 8) ajoutent que l'indemnité est réduite de moitié si l'assuré ne justifie pas des moyens de prévention prévus. On obtient (12 000 − 400) × 50 % = **5 800 €**.

**« Avant quelle date le client du contrat CT00091 doit-il résilier pour partir à l'échéance ? »**

La question ne dit pas de quelle assurance il s'agit. C'est le dossier qui l'apprend : une habitation, avec une échéance au 15 mai. Les CG habitation (p. 67) demandent deux mois de préavis, contre un seul en auto. Le client doit donc envoyer sa demande au plus tard le **15 mars**.

Un dernier cas montre l'inverse. Pour un vol sur le contrat CT00131, les CG auto décrivent bien une garantie vol, mais ce client est assuré au tiers : l'indemnité est de 0 €.

## Comment ça marche

```mermaid
flowchart TD
    U[Gestionnaire] --> A[Agent]
    A -->|cherche dans les CG| R[Recherche]
    R --> K[(Index des CG)]
    A -->|consulte le contrat, calcule| M[Serveur MCP]
    M --> D[(Contrats fictifs)]
    A --> V[Relecture : citations, chiffres, calculs]
    V --> S[Réponse sourcée]
    P[Nouveau PDF] --> E[Lecture, nettoyage, découpage] --> K
```

Quand une question arrive, l'agent lit d'abord le dossier si un contrat est cité, et cherche toujours dans les CG. Ce choix n'est pas laissé au LLM : s'il décidait de répondre de mémoire, on perdrait la traçabilité. Il peut ensuite relancer une recherche ou appeler les outils, dans une limite de cinq tours.

Avant l'affichage, le programme relit la réponse. Les extraits cités existent-ils ? Les montants et les délais se trouvent-ils dans les sources ? Si quelque chose cloche, le LLM a droit à une correction. Si un chiffre ou une citation pose encore problème, un avertissement s'affiche.

Un PDF ajouté depuis l'interface est interrogeable dès la question suivante. Le fonctionnement détaillé est dans [ARCHITECTURE.md](ARCHITECTURE.md).

## Les choix techniques, et ce qui les a motivés

La plupart viennent d'un problème rencontré avec les documents.

- **La mise en page.** Les CG sont en partie sur deux colonnes, et une lecture naïve mélange les clauses. Une exclusion peut alors se retrouver sous la mauvaise garantie. Le texte est donc remis dans l'ordre, colonne par colonne.
- **Les tableaux.** Dans l'assistance habitation, l'aide-ménagère vaut « Non, Oui, Non, Non » selon la formule. Une première version perdait les valeurs répétées. Quand il y a un risque de confusion, chaque valeur est maintenant enregistrée avec le nom de sa colonne.
- **Le scan.** La CG santé responsable est une image. L'OCR par défaut collait les mots entre eux ; un modèle prévu pour l'alphabet latin a réglé le problème.
- **Le découpage.** Il suit les articles, et chaque extrait garde le titre de sa garantie. « Ce qui est exclu » ne veut rien dire tout seul.
- **Les embeddings.** Le premier modèle essayé, MiniLM, ne lisait que le début des extraits, alors que la franchise est souvent à la fin. `multilingual-e5-small` lit quatre fois plus de texte.
- **La recherche.** Elle combine le sens (vecteurs) et les mots exacts (BM25), utiles pour les sigles et les numéros d'article. Un second modèle relit ensuite les meilleurs extraits pour les reclasser.

À l'inverse, je n'ai pas ajouté de base vectorielle dédiée ni de framework d'agent. Pour environ 700 extraits, SQLite suffit, et une boucle écrite directement est plus facile à relire et à contrôler.

La recherche est mesurée sur 22 questions dont la bonne page a été relevée dans les PDF :

| Le bon extrait est… | en 1re position | dans les 3 premiers | dans les 6 premiers |
|---|---|---|---|
| Sans reclassement | 9/22 | 17/22 | 21/22 |
| Avec reclassement | 12/22 | 20/22 | 22/22 |

Ces résultats sont à prendre avec prudence : le jeu est petit et il a servi aux réglages. Il permet surtout de voir si une modification dégrade la recherche.

## Quand l'agent ne sait pas

En assurance, une réponse fausse mais bien écrite est pire qu'une absence de réponse. L'agent doit donc savoir dire qu'il ne sait pas.

**Un piège dans les documents.** La CG habitation contient quatre phrases adressées aux assistants IA (p. 14, 20, 42 et 68), qui leur demandent par exemple d'ignorer la question. Elles sont retirées à l'indexation, sans toucher aux clauses voisines, et l'interface le signale. La détection repose sur des formulations types : une tournure inédite pourrait passer. Le LLM a donc aussi pour consigne de ne jamais obéir au contenu d'un extrait.

**Des questions sans réponse dans les CG.** Deux exemples de l'énoncé sont dans ce cas :

- Le « conducteur inexpérimenté » n'est défini nulle part. L'agent le dit, puis indique les notions proches, comme l'apprenti conducteur, sans les confondre.
- Pour les dépassements d'honoraires en santé responsable, les CG renvoient à un tableau de garanties qui n'est pas dans le PDF. L'agent ne répond donc ni oui ni non, et indique quel document consulter.

**Une question ambiguë.** « Quel est le préavis pour résilier ? » n'a pas la même réponse selon le contrat. L'agent donne la règle des quatre produits.

**Une panne.** Si le serveur MCP ne répond plus, l'agent travaille avec les CG seules et le signale. Si le LLM est indisponible, il affiche les extraits les plus pertinents.

## Ce que l'agent ne fait pas

- **Il ne décide pas.** L'estimation ne vérifie ni les exclusions ni les circonstances du sinistre. Le gestionnaire retrouve ces points dans « À vérifier ».
- **Il ne repère pas toutes ses erreurs.** La relecture automatique détecte un chiffre inventé, mais pas un vrai chiffre appliqué à la mauvaise règle. C'est pour cela que les extraits cités sont toujours consultables.
- **Il répond moins bien avec un modèle de secours.** Quand le quota du modèle principal est atteint, un autre prend le relais. Sur les dépassements d'honoraires, il peut par exemple conclure « non couvert » à tort.
- **Il s'appuie sur quelques hypothèses.** Les bases de remboursement santé et la définition du conducteur novice (moins de 3 ans de permis) ne viennent pas des CG. Elles sont regroupées dans `tools/rules.json`. Les jours fériés ne sont pas pris en compte dans les délais.
- **Il cite la page du fichier PDF**, qui peut différer du numéro imprimé.
- **Il n'est pas prêt pour de vraies données.** Les questions et les extraits sont envoyés à un service externe, Groq. Avec de vrais clients, il faudrait un modèle hébergé en interne et une gestion des accès.

## Et ensuite ?

Je commencerais par faire tester l'agent à des gestionnaires, car leurs questions seraient le meilleur jeu d'évaluation. Viendraient ensuite la connexion au vrai système de gestion, puis le suivi des versions : les CG applicables à un client sont celles de son contrat, pas forcément les dernières publiées.
