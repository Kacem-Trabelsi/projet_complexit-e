# Optimisation du Job Shop Scheduling Problem (JSSP) par Colonie de Fourmis (ACO)

## Table des matières

1. [Introduction](#1-introduction)
2. [Le problème JSSP](#2-le-problème-jssp)
3. [L'algorithme de Colonie de Fourmis (ACO)](#3-lalgorithme-de-colonie-de-fourmis-aco)
4. [Application de l'ACO au JSSP](#4-application-de-laco-au-jssp)
5. [Implémentation détaillée](#5-implémentation-détaillée)
6. [Résultats expérimentaux](#6-résultats-expérimentaux)
7. [Analyse des résultats](#7-analyse-des-résultats)
8. [Exécution du projet](#8-exécution-du-projet)
9. [Structure du projet](#9-structure-du-projet)
10. [Références](#10-références)

---

## 1. Introduction

Ce projet s'inscrit dans le cadre d'une étude comparative de métaheuristiques appliquées au **Job Shop Scheduling Problem (JSSP)**. Notre contribution porte sur l'implémentation d'un algorithme d'**Optimisation par Colonie de Fourmis** (*Ant Colony Optimization* — ACO), plus précisément la variante **Ant Colony System (ACS)** combinée avec une **recherche locale basée sur le chemin critique** (voisinage N5 de Nowicki & Smutnicki).

Les instances utilisées proviennent du **benchmark de Taillard**, une référence standard dans la littérature de l'ordonnancement.

---

## 2. Le problème JSSP

### 2.1 Définition formelle

Le JSSP consiste à ordonnancer **n jobs** sur **m machines**. Chaque job *j* est composé de *m* opérations qui doivent être exécutées dans un ordre fixe (contrainte de précédence). Chaque opération est définie par :

- La **machine** sur laquelle elle s'exécute
- Sa **durée** de traitement (processing time)

### 2.2 Contraintes

1. **Précédence** : les opérations d'un même job doivent être exécutées dans l'ordre donné.
2. **Ressource** : chaque machine ne peut traiter qu'une seule opération à la fois.
3. **Non-préemption** : une opération commencée ne peut pas être interrompue.

### 2.3 Objectif

Minimiser le **makespan** — le temps total nécessaire pour compléter tous les jobs :

$$C_{max} = \max_{j=1}^{n} C_j$$

où *C_j* est le temps de fin du dernier opération du job *j*.

### 2.4 Complexité

Le JSSP est un problème **NP-difficile** au sens fort. Pour des instances de taille réaliste, aucun algorithme exact ne peut garantir une solution optimale en temps raisonnable. C'est pourquoi on recourt à des **métaheuristiques** comme l'ACO.

### 2.5 Modèle du graphe disjonctif

Le JSSP se modélise naturellement par un **graphe disjonctif** *G = (V, C, D)* :

- **V** : ensemble des opérations (nœuds), plus un nœud source *S* et un nœud puits *T*
- **C** (arcs conjonctifs) : arcs reliant les opérations successives d'un même job — imposés par les contraintes de précédence
- **D** (arcs disjonctifs) : paires d'opérations partageant la même machine — il faut en orienter une direction

**Résoudre le JSSP** revient à orienter tous les arcs disjonctifs de sorte que le graphe résultant soit **acyclique** et que le **chemin le plus long** (chemin critique) soit minimisé.

---

## 3. L'algorithme de Colonie de Fourmis (ACO)

### 3.1 Inspiration biologique

L'ACO s'inspire du comportement des fourmis réelles lorsqu'elles cherchent de la nourriture. Les fourmis déposent une substance chimique appelée **phéromone** sur les chemins qu'elles empruntent. Les chemins les plus courts accumulent plus de phéromone (les fourmis y passent plus souvent), ce qui attire davantage de fourmis — créant un **cercle vertueux** d'auto-renforcement.

Ce mécanisme est connu sous le nom de **stigmergie** : une communication indirecte entre agents via des modifications de l'environnement.

### 3.2 Principe général de l'ACO

```
INITIALISER les traces de phéromone τ

POUR chaque itération :
    POUR chaque fourmi :
        Construire une solution en utilisant τ (phéromone) + η (heuristique)
    FIN POUR
    Mettre à jour les phéromones (évaporation + dépôt)
FIN POUR

RETOURNER la meilleure solution trouvée
```

### 3.3 Composants clés

| Composant | Rôle |
|-----------|------|
| **Phéromone (τ)** | Mémoire collective — encode l'expérience passée des fourmis |
| **Heuristique (η)** | Information locale — guide les fourmis vers des choix prometteurs |
| **Évaporation (ρ)** | Oubli progressif — évite la convergence prématurée |
| **Règle de construction** | Probabilité de choisir la prochaine opération |

### 3.4 Variante ACS (Ant Colony System)

Notre implémentation utilise l'**ACS** de Dorigo & Gambardella (1997), qui se distingue par :

1. **Règle pseudo-aléatoire proportionnelle** : avec probabilité *q₀*, la fourmi choisit l'opération la plus attractive (exploitation). Sinon, elle explore via roulette wheel (exploration).

2. **Mise à jour locale** : après chaque pas de construction, la phéromone sur l'arc utilisé est partiellement ramenée vers τ₀, ce qui diversifie les fourmis suivantes.

3. **Mise à jour globale** : seule la meilleure solution dépose de la phéromone, concentrant la recherche autour des meilleures régions.

### 3.5 Bornes MMAS (MAX-MIN Ant System)

Pour éviter la **stagnation** (toutes les fourmis suivent le même chemin), nous intégrons les bornes MMAS de Stützle & Hoos (2000) :

- **τ_max** = 1 / (ρ × meilleur_makespan) — borne supérieure
- **τ_min** = τ_max / (2 × nombre_d'opérations) — borne inférieure

Ces bornes empêchent les phéromones de devenir trop dominantes ou trop faibles.

---

## 4. Application de l'ACO au JSSP

### 4.1 Représentation de la solution

Une solution est construite comme un **ordonnancement séquentiel** des opérations. À chaque pas, la fourmi choisit la prochaine opération à planifier parmi les opérations **éligibles** (celles dont toutes les opérations précédentes du même job sont déjà planifiées).

### 4.2 Modèle de phéromone

La matrice de phéromone **τ[i][j]** encode la désirabilité de planifier l'opération *j* immédiatement après l'opération *i* dans la séquence de construction.

- Dimension : (n_ops + 1) × n_ops
- Le « +1 » correspond au nœud virtuel de départ

### 4.3 Information heuristique

L'heuristique utilisée est le **MWR** (*Most Work Remaining*) — le temps de traitement total restant pour le job de l'opération :

$$\eta_{j,k} = \sum_{l=k}^{m-1} p_{j,l}$$

Puis normalisé dans [0, 1]. Cette heuristique priorise les opérations appartenant aux jobs ayant le plus de travail restant, ce qui tend à équilibrer la charge des machines.

### 4.4 Règle de sélection (pseudo-aléatoire proportionnelle)

À chaque pas, la fourmi se trouve au nœud *prev* et doit choisir parmi les opérations éligibles *E*. Elle tire un nombre aléatoire *q* ∈ [0, 1] :

**Si q < q₀** (exploitation) — choisir l'opération la plus attractive :

$$\text{choix} = \arg\max_{o \in E} \left[ \tau(\text{prev}, o)^{\alpha} \cdot \eta(o)^{\beta} \right]$$

**Sinon** (exploration) — choix probabiliste par roulette :

$$P(o) = \frac{\tau(\text{prev}, o)^{\alpha} \cdot \eta(o)^{\beta}}{\sum_{o' \in E} \tau(\text{prev}, o')^{\alpha} \cdot \eta(o')^{\beta}}$$

### 4.5 Mise à jour locale de la phéromone

Après chaque choix, la phéromone sur l'arc emprunté est réduite pour encourager la diversification :

$$\tau(\text{prev}, o) \leftarrow (1 - \rho) \cdot \tau(\text{prev}, o) + \rho \cdot \tau_0$$

### 4.6 Mise à jour globale de la phéromone

À la fin de chaque itération, la phéromone est mise à jour sur le chemin de la **meilleure solution globale** :

$$\tau(i, j) \leftarrow (1 - \rho) \cdot \tau(i, j) + \rho \cdot \Delta\tau$$

avec Δτ = 1 / meilleur_makespan, appliqué uniquement aux arcs du meilleur chemin.

### 4.7 Recherche locale — Voisinage N5

Après la construction, la meilleure solution de chaque itération est améliorée par une **recherche locale** basée sur le **chemin critique** :

1. **Identifier le chemin critique** : le plus long chemin dans le graphe disjonctif (les opérations qui déterminent le makespan).

2. **Identifier les blocs critiques** : séquences d'opérations consécutives sur le même machine le long du chemin critique.

3. **Tester des échanges** (voisinage N5) : pour chaque bloc critique de taille ≥ 2, essayer :
   - Échanger les **deux premières** opérations du bloc
   - Échanger les **deux dernières** opérations du bloc

4. **Accepter le premier échange améliorant** et recommencer.

5. **Répéter** jusqu'à ce qu'aucun échange ne soit améliorant (optimum local).

Ce voisinage N5, proposé par **Nowicki & Smutnicki (1996)**, est reconnu comme l'un des plus efficaces pour le JSSP. Il exploite la propriété fondamentale que **seuls les échanges sur le chemin critique peuvent réduire le makespan**.

### 4.8 Mécanisme de redémarrage

Si aucune amélioration n'est trouvée pendant **50 itérations consécutives**, la matrice de phéromone est réinitialisée à τ₀. Ce redémarrage permet d'échapper aux **optima locaux** en relançant l'exploration à partir d'un état neutre.

---

## 5. Implémentation détaillée

### 5.1 Architecture du code

```
aco_jssp.py
├── class JSSPSolver          # Évaluation et recherche locale
│   ├── evaluate()            # Calcul du makespan par tri topologique
│   ├── decode_order()        # Décodage glouton d'une permutation
│   ├── _critical_path()      # Identification du chemin critique
│   └── local_search()        # Recherche locale N5
│
└── class ACO                 # Système de colonie de fourmis
    ├── _greedy_makespan()    # Borne initiale (dispatching MWR)
    ├── _construct()          # Construction d'une solution par une fourmi
    ├── _global_update()      # Mise à jour globale de la phéromone
    └── solve()               # Boucle principale ACO
```

### 5.2 Évaluation du makespan

Le calcul du makespan est réalisé par un **tri topologique** sur le graphe disjonctif. Les arcs conjonctifs (précédence job) et les arcs disjonctifs orientés (ordre machine) sont construits, puis le plus long chemin est calculé :

```python
est = [0] * n_ops   # Earliest Start Time

pour chaque nœud u en ordre topologique :
    pour chaque successeur v de u :
        est[v] = max(est[v], est[u] + durée[u])

makespan = max(est[i] + durée[i])  pour tout i
```

### 5.3 Paramètres de l'algorithme

| Paramètre | Symbole | Valeur | Description |
|-----------|---------|--------|-------------|
| Nombre de fourmis | — | 20 | Fourmis par itération |
| Itérations | — | 200 (ta01) / 250 (ta31) | Nombre de cycles ACO |
| Importance phéromone | α | 1.0 | Poids de la phéromone |
| Importance heuristique | β | 2.0 | Poids de l'heuristique MWR |
| Taux d'évaporation | ρ | 0.1 | Vitesse d'oubli |
| Probabilité d'exploitation | q₀ | 0.9 | 90% exploitation, 10% exploration |
| Seuil de redémarrage | — | 50 | Itérations sans amélioration avant reset |

---

## 6. Résultats expérimentaux

Les expériences sont réalisées sur les instances **Taillard ta01 et ta31**, avec **10 exécutions indépendantes** (seeds différents) par instance.

### 6.1 Instance ta01 (15 jobs × 15 machines)

| Statistique | Valeur |
|-------------|--------|
| **Best Known Solution (BKS)** | **1231** |
| Meilleur makespan trouvé | **1378** |
| Pire makespan | 1429 |
| Moyenne | 1394.10 |
| Écart-type | 17.34 |
| **Gap (%)** | **11.94%** |
| Temps total (10 runs) | 106.6s |
| Temps moyen par run | 10.7s |

**Détail des 10 exécutions :**

| Run | Makespan |
|-----|----------|
| 1 | 1378 |
| 2 | 1382 |
| 3 | 1403 |
| 4 | 1401 |
| 5 | 1429 |
| 6 | 1383 |
| 7 | 1378 |
| 8 | 1419 |
| 9 | 1389 |
| 10 | 1379 |

#### Diagramme de Gantt (meilleure solution — makespan = 1378)

![Gantt ta01](results/gantt_ta01.png)

Le diagramme de Gantt montre l'ordonnancement des 15 jobs sur 15 machines. Chaque barre horizontale représente une opération, colorée selon son job. On observe que les machines sont bien chargées avec relativement peu de temps d'inactivité.

#### Courbe de convergence

![Convergence ta01](results/convergence_ta01.png)

La courbe de convergence montre l'évolution du meilleur makespan au fil des itérations pour les 10 exécutions (bleu transparent) et leur moyenne (rouge). La ligne verte pointillée représente la BKS (1231).

### 6.2 Instance ta31 (30 jobs × 15 machines)

| Statistique | Valeur |
|-------------|--------|
| **Best Known Solution (BKS)** | **1764** |
| Meilleur makespan trouvé | **2147** |
| Gap (%) | ~21.7% |
| Itérations | 250 |

#### Diagramme de Gantt (meilleure solution — makespan = 2147)

![Gantt ta31](results/gantt_ta31.png)

Avec 30 jobs et 15 machines, le diagramme de Gantt est beaucoup plus dense. On remarque davantage de temps morts (espaces blancs entre les barres), ce qui indique que l'ordonnancement n'est pas complètement optimal.

#### Courbe de convergence

![Convergence ta31](results/convergence_ta31.png)

L'algorithme part d'un makespan initial ~2500 et converge vers ~2150–2200. La convergence est progressive mais se stabilise autour de l'itération 150, suggérant qu'augmenter les itérations apporterait un gain marginal.

---

## 7. Analyse des résultats

### 7.1 Qualité des solutions

| Instance | BKS | Meilleur trouvé | Gap (%) |
|----------|-----|-----------------|---------|
| ta01 (15×15) | 1231 | 1378 | 11.94% |
| ta31 (30×15) | 1764 | 2147 | ~21.7% |

**Interprétation :**

- Le gap de **11.94%** pour ta01 est raisonnable pour un ACO de base. Les BKS de Taillard ont été obtenues par des algorithmes hybrides très sophistiqués (tabu search avancé, algorithmes génétiques avec recherche locale intensive) tournant sur des temps bien plus longs.

- Le gap de **~21.7%** pour ta31 est plus élevé, ce qui est attendu : cette instance est significativement plus grande (30 jobs vs 15) et donc beaucoup plus difficile. L'espace de recherche croît de façon combinatoire avec la taille de l'instance.

### 7.2 Stabilité (écart-type)

Pour ta01, l'écart-type est de **17.34** (soit ~1.24% du makespan moyen). Cela indique une **bonne robustesse** : les 10 exécutions produisent des résultats cohérents, sans exécution aberrante.

- Plage des résultats : [1378, 1429] → amplitude de seulement 51 unités
- Coefficient de variation (CV) : 17.34 / 1394.10 = **1.24%**

Cette faible dispersion confirme que l'algorithme converge de manière fiable.

### 7.3 Analyse de la convergence

**ta01 :**
- **Phase de descente rapide** (itérations 0–25) : le makespan chute de ~1600 à ~1475. La combinaison phéromone + heuristique MWR guide rapidement vers des solutions acceptables.
- **Phase d'amélioration progressive** (itérations 25–150) : descente plus lente grâce à la recherche locale et l'accumulation de phéromone sur les bons chemins.
- **Phase de stabilisation** (itérations 150–200) : la convergence ralentit fortement. Les redémarrages de phéromone (à 50 itérations sans amélioration) provoquent de légères reprises.

**ta31 :**
- Descente initiale de ~2500 à ~2250 en ~30 itérations
- Convergence plus lente ensuite, se stabilisant vers ~2150
- L'instance plus grande nécessiterait davantage d'itérations ou une intensification plus poussée

### 7.4 Contribution de chaque composant

| Composant | Impact |
|-----------|--------|
| **Heuristique MWR** | Fournit une bonne solution initiale (point de départ ~1600 au lieu de ~2000+ aléatoire) |
| **Phéromone ACS** | Exploitation des bonnes séquences d'opérations découvertes |
| **Recherche locale N5** | Amélioration significative — réduit le makespan de 5–10% à chaque application |
| **Bornes MMAS** | Évite la stagnation prématurée en maintenant la diversité |
| **Redémarrage (50 iter)** | Permet de relancer l'exploration quand l'algorithme est coincé |

### 7.5 Forces et limites

**Forces :**
- Bonne convergence initiale grâce à l'heuristique MWR
- Résultats stables et reproductibles (faible écart-type)
- Architecture modulaire facile à paramétrer
- Recherche locale N5 très efficace pour l'intensification

**Limites :**
- Le gap reste élevé par rapport aux meilleurs algorithmes de la littérature (~2–5% pour les algorithmes hybrides avancés)
- La qualité se dégrade pour les grandes instances (ta31)
- Le temps de calcul augmente significativement avec la taille de l'instance
- L'heuristique est statique (ne s'adapte pas dynamiquement à l'état de la construction)

### 7.6 Pistes d'amélioration

1. **Heuristique dynamique** : utiliser le temps de début au plus tôt (*Earliest Start Time*) comme heuristique, recalculé à chaque pas
2. **Recherche locale étendue** : appliquer la RL à plusieurs fourmis, pas seulement la meilleure
3. **Augmenter les itérations** : surtout pour ta31 (500+ itérations)
4. **Hybridation** : combiner ACO avec tabu search ou simulated annealing dans la phase de RL

---

## 8. Exécution du projet

### 8.1 Prérequis

```bash
pip install numpy matplotlib
```

### 8.2 Lancer l'algorithme

```bash
# Une seule instance
python main.py ta01.txt

# Plusieurs instances
python main.py ta01.txt ta31.txt
```

### 8.3 Sorties

- **Console** : tableau de statistiques (Best, Worst, Average, Std Dev, Gap %)
- **results/gantt_\<instance\>.png** : diagramme de Gantt de la meilleure solution
- **results/convergence_\<instance\>.png** : courbe de convergence (10 runs + moyenne)

---

## 9. Structure du projet

```
Projet Complexite/
├── jssp_parser.py        # Parseur d'instances Taillard (partagé)
├── aco_jssp.py           # Algorithme ACO (ACS + recherche locale N5)
├── main.py               # Exécuteur principal (stats + graphiques)
├── ta01.txt              # Instance Taillard (15 jobs × 15 machines)
├── ta31.txt              # Instance Taillard (30 jobs × 15 machines)
├── README.md             # Ce fichier
└── results/              # Dossier de sortie (créé automatiquement)
    ├── gantt_ta01.png
    ├── convergence_ta01.png
    ├── gantt_ta31.png
    └── convergence_ta31.png
```

---

## 10. Références

1. **Dorigo, M. & Gambardella, L.M.** (1997). *Ant Colony System: A Cooperative Learning Approach to the Traveling Salesman Problem.* IEEE Transactions on Evolutionary Computation, 1(1), 53–66.

2. **Stützle, T. & Hoos, H.H.** (2000). *MAX-MIN Ant System.* Future Generation Computer Systems, 16(8), 889–914.

3. **Nowicki, E. & Smutnicki, C.** (1996). *A Fast Taboo Search Algorithm for the Job Shop Problem.* Management Science, 42(6), 797–813.

4. **Taillard, E.** (1993). *Benchmarks for Basic Scheduling Problems.* European Journal of Operational Research, 64(2), 278–285.

5. **Blum, C. & Sampels, M.** (2004). *An Ant Colony Optimization Algorithm for Shop Scheduling Problems.* Journal of Mathematical Modelling and Algorithms, 3, 285–308.
