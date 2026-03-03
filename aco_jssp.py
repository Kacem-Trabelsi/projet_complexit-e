"""
Optimisation par Colonie de Fourmis (variante ACS — Ant Colony System)
pour le Job Shop Scheduling Problem (JSSP).

Inclut une recherche locale basée sur le chemin critique
(voisinage N5 de Nowicki & Smutnicki).

Fichier principal de l'algorithme, contient deux classes :
  - JSSPSolver : évaluation d'un ordonnancement et recherche locale
  - ACO        : système de colonie de fourmis (construction + phéromone)
"""

import numpy as np
from collections import deque


# ======================================================================
# Classe JSSPSolver — Évaluation et Recherche Locale
# ======================================================================

class JSSPSolver:
    """
    Classe utilitaire pour le JSSP.
    Fournit l'évaluation d'un ordonnancement (calcul du makespan),
    le décodage d'une permutation d'opérations en ordonnancement,
    l'identification du chemin critique, et la recherche locale N5.
    """

    def __init__(self, n_jobs, n_machines, jobs):
        """
        Initialise le solveur avec les données de l'instance JSSP.

        Paramètres :
            n_jobs     : nombre de jobs (tâches)
            n_machines : nombre de machines
            jobs       : liste de jobs, où jobs[j] = [(machine, durée), ...]
                         décrit les opérations du job j dans l'ordre de précédence
        """
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.jobs = jobs
        # Nombre total d'opérations dans l'instance (chaque job a n_machines opérations)
        self.n_ops = n_jobs * n_machines

        # Dictionnaire de correspondance : (job, machine) → indice de l'opération dans le job
        # Exemple : _jm_op[(2, 5)] = 3 signifie que l'opération n°3 du job 2 s'exécute sur la machine 5
        self._jm_op = {}
        for j in range(n_jobs):
            for k, (m, _) in enumerate(jobs[j]):
                self._jm_op[(j, m)] = k

        # Tableau des durées de traitement pour chaque opération,
        # indexé par l'identifiant unique de l'opération (j * n_machines + k)
        self._dur = np.empty(self.n_ops, dtype=np.int64)
        for j in range(n_jobs):
            for k in range(n_machines):
                self._dur[j * n_machines + k] = jobs[j][k][1]

    def _oid(self, j, k):
        """
        Calcule l'identifiant unique d'une opération à partir
        du numéro de job j et de l'indice de l'opération k dans ce job.
        Formule : id = j × n_machines + k
        """
        return j * self.n_machines + k

    def _jk(self, idx):
        """
        Opération inverse de _oid : retrouve (job, indice_opération)
        à partir de l'identifiant unique idx.
        """
        return idx // self.n_machines, idx % self.n_machines

    # ------------------------------------------------------------------
    # Évaluation d'un ordonnancement par tri topologique
    # sur le graphe disjonctif
    # ------------------------------------------------------------------

    def evaluate(self, machine_orders):
        """
        Calcule le makespan et l'ordonnancement complet à partir
        de l'ordre de passage des jobs sur chaque machine.

        Paramètre :
            machine_orders : liste de listes, machine_orders[m] = [j1, j2, ...]
                             donne l'ordre dans lequel les jobs passent sur la machine m

        Retourne :
            makespan : durée totale (temps de fin du dernier job)
            sched    : dictionnaire {(job, op): (début, fin, machine)}

        Méthode : on construit le graphe disjonctif orienté (DAG) puis on calcule
        le plus long chemin via un tri topologique (algorithme de Kahn).
        Le makespan est la longueur du plus long chemin (= chemin critique).
        """
        nj, nm, n = self.n_jobs, self.n_machines, self.n_ops

        # --- Construction du graphe disjonctif ---

        # Liste d'adjacence et degrés entrants pour le tri topologique
        adj = [[] for _ in range(n)]
        indeg = [0] * n

        # 1) Arcs CONJONCTIFS : contraintes de précédence au sein de chaque job
        #    Pour chaque job j, l'opération k doit précéder l'opération k+1
        for j in range(nj):
            for k in range(nm - 1):
                u, v = self._oid(j, k), self._oid(j, k + 1)
                adj[u].append(v)
                indeg[v] += 1

        # 2) Arcs DISJONCTIFS orientés : ordre de passage sur chaque machine
        #    Pour chaque machine m, le job en position p doit précéder celui en position p+1
        for m in range(nm):
            mo = machine_orders[m]
            for p in range(len(mo) - 1):
                # Trouver l'identifiant de l'opération du job mo[p] sur la machine m
                u = self._oid(mo[p], self._jm_op[(mo[p], m)])
                # Idem pour le job suivant mo[p+1] sur la machine m
                v = self._oid(mo[p + 1], self._jm_op[(mo[p + 1], m)])
                adj[u].append(v)
                indeg[v] += 1

        # --- Tri topologique + calcul du plus long chemin ---

        # est[i] = Earliest Start Time (temps de début au plus tôt) de l'opération i
        est = np.zeros(n, dtype=np.int64)

        # File des nœuds sans prédécesseur (degré entrant = 0)
        q = deque(i for i in range(n) if indeg[i] == 0)
        visited = 0

        while q:
            u = q.popleft()
            visited += 1
            # Temps de fin de l'opération u
            finish_u = est[u] + self._dur[u]
            # Propager vers tous les successeurs de u
            for v in adj[u]:
                # Le successeur v ne peut commencer qu'après la fin de u
                if finish_u > est[v]:
                    est[v] = finish_u
                indeg[v] -= 1
                # Quand tous les prédécesseurs de v sont traités, on l'ajoute à la file
                if indeg[v] == 0:
                    q.append(v)

        # Détection de cycle (ne devrait pas arriver avec un ordonnancement valide)
        if visited != n:
            return float('inf'), {}

        # Le makespan est le temps de fin maximal parmi toutes les opérations
        end_times = est + self._dur
        makespan = int(end_times.max())

        # Construction du dictionnaire d'ordonnancement détaillé
        # sched[(j, k)] = (temps_début, temps_fin, machine)
        sched = {}
        for j in range(nj):
            for k in range(nm):
                i = self._oid(j, k)
                sched[(j, k)] = (int(est[i]), int(end_times[i]), self.jobs[j][k][0])
        return makespan, sched

    # ------------------------------------------------------------------
    # Décodage glouton d'une permutation d'opérations
    # ------------------------------------------------------------------

    def decode_order(self, order):
        """
        Décode une séquence de construction (permutation d'opérations)
        en un ordonnancement concret en utilisant un placement glouton
        « au plus tôt » (left-justified scheduling).

        Paramètre :
            order : liste d'identifiants d'opérations dans l'ordre de construction

        Retourne :
            makespan : durée totale
            sched    : dictionnaire {(job, op): (début, fin, machine)}
            mo       : ordres machine extraits (machine_orders)

        Pour chaque opération dans l'ordre donné, on la planifie au plus tôt
        en respectant : (1) la fin de l'opération précédente du même job,
        et (2) la fin de la dernière opération sur la même machine.
        """
        nj, nm = self.n_jobs, self.n_machines
        # Temps de fin du dernier opération planifiée pour chaque job
        job_end = [0] * nj
        # Temps de fin de la dernière opération planifiée sur chaque machine
        mach_end = [0] * nm
        # Compteur : prochaine opération à planifier pour chaque job
        job_next = [0] * nj
        # Ordres machine reconstruits (pour chaque machine, la liste des jobs dans l'ordre)
        mo = [[] for _ in range(nm)]
        # Ordonnancement résultat
        sched = {}

        for oid in order:
            # Retrouver le job j et l'indice d'opération k à partir de l'identifiant
            j, k = self._jk(oid)
            # Récupérer la machine et la durée de cette opération
            m, d = self.jobs[j][k]
            # Temps de début = max(fin du job, fin de la machine)
            # Car l'opération ne peut commencer que quand le job ET la machine sont libres
            s = max(job_end[j], mach_end[m])
            sched[(j, k)] = (s, s + d, m)
            # Mettre à jour les temps de fin
            job_end[j] = s + d
            mach_end[m] = s + d
            # Enregistrer l'ordre de passage sur la machine
            mo[m].append(j)
            job_next[j] += 1

        return max(mach_end), sched, mo

    # ------------------------------------------------------------------
    # Reconstruction d'un ordre de construction à partir d'un ordonnancement
    # ------------------------------------------------------------------

    def order_from_schedule(self, sched):
        """
        Génère une séquence de construction à partir d'un ordonnancement existant
        en triant toutes les opérations par temps de début croissant.

        Utilisé après la recherche locale pour convertir l'ordonnancement amélioré
        en une séquence compatible avec le modèle de phéromone.
        """
        ops = sorted(
            ((sched[(j, k)][0], j, k)
             for j in range(self.n_jobs)
             for k in range(self.n_machines)),
        )
        return [self._oid(j, k) for _, j, k in ops]

    # ------------------------------------------------------------------
    # Calcul du chemin critique (remontée arrière)
    # ------------------------------------------------------------------

    def _critical_path(self, mo, sched, makespan):
        """
        Identifie le chemin critique dans l'ordonnancement.

        Le chemin critique est le plus long chemin dans le graphe disjonctif.
        Il détermine le makespan : toute réduction du makespan doit passer
        par une modification d'au moins une opération sur ce chemin.

        Méthode : on part de l'opération qui finit au makespan et on remonte
        de prédécesseur en prédécesseur (celui dont fin = début du nœud courant).

        Retourne : liste d'identifiants d'opérations formant le chemin critique
        """
        nj, nm, n = self.n_jobs, self.n_machines, self.n_ops

        # Tableau des temps de début de chaque opération
        st = np.empty(n, dtype=np.int64)
        for j in range(nj):
            for k in range(nm):
                st[self._oid(j, k)] = sched[(j, k)][0]

        # Construction de la liste des prédécesseurs pour chaque opération
        preds = [[] for _ in range(n)]

        # Prédécesseurs de type JOB : l'opération k-1 du même job précède l'opération k
        for j in range(nj):
            for k in range(1, nm):
                preds[self._oid(j, k)].append(self._oid(j, k - 1))

        # Prédécesseurs de type MACHINE : l'opération précédente sur la même machine
        for m in range(nm):
            for p in range(1, len(mo[m])):
                jc, jp = mo[m][p], mo[m][p - 1]
                preds[self._oid(jc, self._jm_op[(jc, m)])].append(
                    self._oid(jp, self._jm_op[(jp, m)]))

        # Trouver le nœud terminal du chemin critique (celui qui finit au makespan)
        end_node = int(np.argmax(st + self._dur))

        # Remontée arrière : suivre les prédécesseurs dont la fin coïncide
        # exactement avec le début du nœud courant (= arc critique)
        path = []
        cur = end_node
        while cur is not None:
            path.append(cur)
            nxt = None
            for p in preds[cur]:
                # Si fin(prédécesseur) == début(courant), c'est un arc critique
                if st[p] + self._dur[p] == st[cur]:
                    nxt = p
                    break
            cur = nxt

        # Inverser pour obtenir le chemin dans l'ordre chronologique
        path.reverse()
        return path

    # ------------------------------------------------------------------
    # Recherche locale — Voisinage N5 (Nowicki & Smutnicki)
    # ------------------------------------------------------------------

    def local_search(self, machine_orders, max_iters=100):
        """
        Améliore un ordonnancement par recherche locale sur le voisinage N5.

        Principe du voisinage N5 :
          1. Trouver le chemin critique
          2. Identifier les « blocs critiques » : séquences d'opérations
             consécutives sur la même machine le long du chemin critique
          3. Pour chaque bloc de taille ≥ 2, essayer d'échanger :
             - Les deux premières opérations du bloc
             - Les deux dernières opérations du bloc (si taille ≥ 3)
          4. Accepter le premier échange qui améliore le makespan
          5. Répéter jusqu'à ce qu'aucun échange ne soit améliorant (optimum local)

        Théorème (Nowicki & Smutnicki) : seuls les échanges sur le chemin
        critique peuvent réduire le makespan.

        Paramètres :
            machine_orders : ordres machine actuels à améliorer
            max_iters      : nombre maximal d'itérations de recherche locale

        Retourne :
            best_ms    : meilleur makespan trouvé
            best_sched : ordonnancement correspondant
            mo         : ordres machine améliorés
        """
        # Copie profonde des ordres machine pour ne pas modifier l'original
        mo = [list(row) for row in machine_orders]
        # Évaluer l'ordonnancement de départ
        best_ms, best_sched = self.evaluate(mo)

        for _ in range(max_iters):
            # Étape 1 : Identifier le chemin critique
            path = self._critical_path(mo, best_sched, best_ms)

            # Étape 2 : Décomposer le chemin critique en blocs critiques
            # Un bloc critique = suite d'opérations consécutives sur la même machine
            j0, k0 = self._jk(path[0])
            cur_m = self.jobs[j0][k0][0]  # Machine de la première opération
            blk = [path[0]]               # Bloc en cours de construction
            blocks = []                   # Liste des blocs critiques trouvés

            for idx in range(1, len(path)):
                j, k = self._jk(path[idx])
                m = self.jobs[j][k][0]
                if m == cur_m:
                    # Même machine → on étend le bloc courant
                    blk.append(path[idx])
                else:
                    # Changement de machine → sauvegarder le bloc si taille ≥ 2
                    if len(blk) >= 2:
                        blocks.append((cur_m, blk))
                    # Commencer un nouveau bloc
                    blk = [path[idx]]
                    cur_m = m
            # Ne pas oublier le dernier bloc
            if len(blk) >= 2:
                blocks.append((cur_m, blk))

            # Étape 3 : Tester les échanges N5 dans chaque bloc critique
            improved = False
            for m, block in blocks:
                # Échanges à tester : premier couple, et dernier couple si bloc ≥ 3
                swaps = [(block[0], block[1])]
                if len(block) >= 3:
                    swaps.append((block[-2], block[-1]))

                for oa, ob in swaps:
                    # Identifier les jobs des deux opérations à échanger
                    ja = self._jk(oa)[0]
                    jb = self._jk(ob)[0]
                    # Trouver leurs positions dans l'ordre de la machine m
                    pa = mo[m].index(ja)
                    pb = mo[m].index(jb)
                    # Effectuer l'échange
                    mo[m][pa], mo[m][pb] = mo[m][pb], mo[m][pa]
                    # Évaluer le nouvel ordonnancement
                    ms, sc = self.evaluate(mo)
                    if ms < best_ms:
                        # Amélioration trouvée → on accepte et on recommence
                        best_ms, best_sched = ms, sc
                        improved = True
                        break
                    # Pas d'amélioration → annuler l'échange
                    mo[m][pa], mo[m][pb] = mo[m][pb], mo[m][pa]

                if improved:
                    break  # Recommencer la recherche depuis le nouveau chemin critique

            # Si aucun échange améliorant n'a été trouvé, on a atteint un optimum local
            if not improved:
                break

        return best_ms, best_sched, mo


# ======================================================================
# Classe ACO — Système de Colonie de Fourmis (Ant Colony System)
# ======================================================================

class ACO:
    """
    Implémentation de l'Ant Colony System (ACS) pour le JSSP,
    avec bornes de phéromone MMAS (MAX-MIN Ant System)
    et recherche locale optionnelle.

    Principes :
      - Chaque fourmi construit un ordonnancement complet en choisissant
        les opérations une par une selon la phéromone et l'heuristique
      - La meilleure fourmi de chaque itération est améliorée par recherche locale
      - La phéromone est mise à jour globalement sur la meilleure solution connue
      - Un mécanisme de redémarrage réinitialise la phéromone après stagnation
    """

    def __init__(self, solver, *, n_ants=20, n_iterations=200,
                 alpha=1.0, beta=2.0, rho=0.1, q0=0.9,
                 use_local_search=True, seed=None):
        """
        Initialise l'algorithme ACO.

        Paramètres :
            solver           : instance de JSSPSolver contenant les données du problème
            n_ants           : nombre de fourmis par itération
            n_iterations     : nombre d'itérations (cycles) de l'algorithme
            alpha            : poids de la phéromone dans la règle de sélection (τ^α)
            beta             : poids de l'heuristique dans la règle de sélection (η^β)
            rho              : taux d'évaporation de la phéromone (entre 0 et 1)
            q0               : probabilité d'exploitation (vs exploration), entre 0 et 1
                               q0 = 0.9 → 90% du temps on choisit la meilleure option
            use_local_search : activer la recherche locale N5 (True/False)
            seed             : graine aléatoire pour la reproductibilité
        """
        self.solver = solver
        self.n_ants = n_ants
        self.n_iters = n_iterations
        self.alpha = alpha     # Importance de la phéromone
        self.beta = beta       # Importance de l'heuristique
        self.rho = rho         # Taux d'évaporation
        self.q0 = q0           # Probabilité d'exploitation
        self.use_ls = use_local_search
        # Générateur aléatoire avec graine pour reproductibilité
        self.rng = np.random.default_rng(seed)

        s = solver
        n = s.n_ops
        nj, nm = s.n_jobs, s.n_machines

        # ----------------------------------------------------------
        # Calcul de l'heuristique statique η (eta)
        # Stratégie MWR (Most Work Remaining) : pour chaque opération,
        # η = temps de traitement total restant pour le job.
        # Intuition : prioriser les jobs qui ont le plus de travail restant
        # permet d'équilibrer la charge des machines.
        # ----------------------------------------------------------
        self.eta = np.zeros(n)
        for j in range(nj):
            # Calculer le temps total de traitement du job j
            rem = sum(d for _, d in s.jobs[j])
            for k in range(nm):
                # Pour l'opération k du job j, η = travail restant à partir de k
                self.eta[s._oid(j, k)] = rem
                rem -= s.jobs[j][k][1]
        # Normaliser η dans [0, 1] pour éviter des valeurs trop grandes
        mx = self.eta.max()
        if mx > 0:
            self.eta /= mx
        # Plancher à 0.001 pour éviter les probabilités nulles
        self.eta = np.maximum(self.eta, 1e-3)

        # ----------------------------------------------------------
        # Initialisation de la phéromone
        # On commence par calculer une borne supérieure via un dispatching
        # glouton MWR, puis on initialise τ₀ = 1 / (n_ops × makespan_initial)
        # ----------------------------------------------------------
        self._init_ms = self._greedy_makespan()

        # τ₀ : valeur initiale de la phéromone (petite mais non nulle)
        self.tau0 = 1.0 / (n * self._init_ms)

        # Matrice de phéromone : τ[prev_op][next_op]
        # Dimension (n_ops+1) × n_ops : le +1 est le nœud virtuel de départ
        # Chaque case τ[i][j] représente la désirabilité de planifier
        # l'opération j immédiatement après l'opération i
        self.pheromone = np.full((n + 1, n), self.tau0)

        # Bornes MMAS pour empêcher la stagnation :
        # τ_max : borne supérieure — empêche une phéromone trop dominante
        # τ_min : borne inférieure — maintient un minimum d'exploration
        self.tau_max = 1.0 / (self.rho * self._init_ms)
        self.tau_min = self.tau_max / (2 * n)

    # ------------------------------------------------------------------
    # Dispatching glouton MWR pour obtenir une borne supérieure initiale
    # ------------------------------------------------------------------

    def _greedy_makespan(self):
        """
        Construit une solution initiale par la règle de dispatching
        MWR (Most Work Remaining) : à chaque étape, on planifie
        l'opération du job ayant le plus de travail restant.

        Cette solution sert à calibrer la valeur initiale de la phéromone.
        Un bon τ₀ évite que les fourmis errent trop au début.

        Retourne : le makespan de la solution gloutonne
        """
        s = self.solver
        nj, nm = s.n_jobs, s.n_machines
        # Travail restant pour chaque job (initialement = temps total)
        rem = [sum(s.jobs[j][k][1] for k in range(nm)) for j in range(nj)]
        # Prochaine opération à planifier pour chaque job
        nxt = [0] * nj
        order = []
        for _ in range(s.n_ops):
            # Choisir le job avec le plus de travail restant
            bj = max((j for j in range(nj) if nxt[j] < nm), key=lambda j: rem[j])
            order.append(s._oid(bj, nxt[bj]))
            # Mettre à jour le travail restant
            rem[bj] -= s.jobs[bj][nxt[bj]][1]
            nxt[bj] += 1
        # Décoder la permutation en ordonnancement et retourner le makespan
        ms, _, _ = s.decode_order(order)
        return ms

    # ------------------------------------------------------------------
    # Construction d'une solution par une fourmi
    # ------------------------------------------------------------------

    def _construct(self):
        """
        Une fourmi construit un ordonnancement complet en choisissant
        les opérations une par une parmi les opérations éligibles.

        À chaque pas :
          1. Identifier les opérations éligibles (dont toutes les opérations
             précédentes du même job sont déjà planifiées)
          2. Calculer le score de chaque opération : τ^α × η^β
          3. Appliquer la règle pseudo-aléatoire proportionnelle :
             - Avec probabilité q₀ : choisir l'opération de score maximal (exploitation)
             - Sinon : choisir par roulette proportionnelle aux scores (exploration)
          4. Mise à jour locale de la phéromone (diversification)

        Retourne : liste d'identifiants d'opérations (séquence de construction)
        """
        s = self.solver
        nj, nm = s.n_jobs, s.n_machines
        # nxt[j] = indice de la prochaine opération non planifiée du job j
        nxt = np.zeros(nj, dtype=np.int32)
        order = []
        # prev = dernière opération planifiée (nœud virtuel de départ au début)
        prev = s.n_ops

        # Boucle : planifier les n_ops opérations une par une
        for _ in range(s.n_ops):
            # --- Identifier les opérations éligibles ---
            # Un job j est éligible si nxt[j] < n_machines (il lui reste des opérations)
            mask = nxt < nm
            ej = np.where(mask)[0]          # Indices des jobs éligibles
            eops = ej * nm + nxt[ej]        # Identifiants des opérations éligibles

            # --- Calculer les scores d'attractivité ---
            # score(o) = τ(prev, o)^α × η(o)^β
            ph = self.pheromone[prev, eops]  # Phéromone sur les arcs (prev → chaque opération)
            h = self.eta[eops]               # Heuristique (travail restant normalisé)
            scores = np.power(ph, self.alpha) * np.power(h, self.beta)

            # --- Règle pseudo-aléatoire proportionnelle (ACS) ---
            if self.rng.random() < self.q0:
                # EXPLOITATION : choisir l'opération avec le meilleur score
                idx = int(np.argmax(scores))
            else:
                # EXPLORATION : sélection par roulette (probabiliste)
                # P(o) = score(o) / Σ scores
                tot = scores.sum()
                if tot > 0:
                    probs = scores / tot
                else:
                    # Cas dégénéré : distribution uniforme
                    probs = np.ones(len(eops)) / len(eops)
                idx = int(self.rng.choice(len(eops), p=probs))

            # Enregistrer l'opération choisie
            chosen = int(eops[idx])
            order.append(chosen)
            nxt[int(ej[idx])] += 1

            # --- Mise à jour LOCALE de la phéromone (spécifique à ACS) ---
            # On réduit la phéromone sur l'arc emprunté vers τ₀ pour que
            # les fourmis suivantes soient incitées à explorer d'autres chemins.
            # Formule : τ(prev, o) ← (1 − ρ) × τ(prev, o) + ρ × τ₀
            self.pheromone[prev, chosen] = (
                (1 - self.rho) * self.pheromone[prev, chosen]
                + self.rho * self.tau0
            )
            prev = chosen

        return order

    # ------------------------------------------------------------------
    # Mise à jour GLOBALE de la phéromone
    # ------------------------------------------------------------------

    def _global_update(self, best_order, best_ms):
        """
        Met à jour la phéromone globalement en utilisant la meilleure
        solution trouvée jusqu'ici (best-so-far).

        Étapes :
          1. Évaporation : τ(i,j) ← (1 − ρ) × τ(i,j) pour tous les arcs
             → les anciens chemins perdent progressivement leur attractivité
          2. Dépôt : renforcer les arcs de la meilleure solution
             → Δτ = 1 / meilleur_makespan (plus le makespan est petit, plus on dépose)
          3. Écrêtage MMAS : borner τ dans [τ_min, τ_max]
             → évite la convergence prématurée (τ_max) et maintient l'exploration (τ_min)
        """
        # 1) Évaporation sur toute la matrice
        self.pheromone *= (1 - self.rho)

        # 2) Dépôt de phéromone sur le chemin de la meilleure solution
        delta = 1.0 / best_ms
        prev = self.solver.n_ops  # Nœud virtuel de départ
        for o in best_order:
            self.pheromone[prev, o] += self.rho * delta
            prev = o

        # 3) Appliquer les bornes MMAS [τ_min, τ_max]
        np.clip(self.pheromone, self.tau_min, self.tau_max, out=self.pheromone)

    # ------------------------------------------------------------------
    # Boucle principale de l'algorithme ACO
    # ------------------------------------------------------------------

    def solve(self, verbose=False):
        """
        Exécute l'algorithme ACO complet.

        Pour chaque itération :
          1. Chaque fourmi construit une solution (construction probabiliste)
          2. On garde la meilleure solution de l'itération
          3. On améliore cette solution par recherche locale N5 (optionnel)
          4. Si c'est un nouveau meilleur global, on met à jour les bornes MMAS
          5. On met à jour la phéromone globalement
          6. Si stagnation (50 itérations sans amélioration), on réinitialise la phéromone

        Paramètre :
            verbose : si True, affiche la progression tous les 50 itérations

        Retourne :
            best_ms    : meilleur makespan trouvé sur toutes les itérations
            best_sched : ordonnancement correspondant {(job, op): (début, fin, machine)}
            convergence: liste des meilleurs makespans à chaque itération (pour le graphique)
        """
        s = self.solver
        best_ms = float('inf')      # Meilleur makespan global
        best_sched = None            # Meilleur ordonnancement global
        best_order = None            # Meilleure séquence de construction
        convergence = []             # Historique de convergence
        no_improve = 0               # Compteur d'itérations sans amélioration

        for it in range(self.n_iters):
            # --- Phase 1 : Construction par toutes les fourmis ---
            it_best_ms = float('inf')
            it_best_order = None
            it_best_mo = None

            for _ in range(self.n_ants):
                # Chaque fourmi construit une solution
                order = self._construct()
                # Décoder en ordonnancement et récupérer les ordres machine
                ms, sched, mo = s.decode_order(order)
                # Garder la meilleure solution de cette itération
                if ms < it_best_ms:
                    it_best_ms = ms
                    it_best_order = order
                    it_best_mo = mo

            # --- Phase 2 : Recherche locale sur la meilleure fourmi ---
            # On n'applique la RL qu'à la meilleure fourmi de l'itération
            # (et non à toutes) pour limiter le temps de calcul
            if self.use_ls and it_best_mo is not None:
                ls_ms, ls_sched, _ = s.local_search(it_best_mo)
                if ls_ms <= it_best_ms:
                    it_best_ms = ls_ms
                    # Convertir l'ordonnancement amélioré en séquence de construction
                    it_best_order = s.order_from_schedule(ls_sched)

            # --- Phase 3 : Mise à jour du meilleur global ---
            if it_best_ms < best_ms:
                best_ms = it_best_ms
                best_order = it_best_order
                _, best_sched, _ = s.decode_order(best_order)
                # Recalculer les bornes MMAS avec le nouveau meilleur makespan
                # Plus le makespan est petit, plus les bornes sont serrées
                # → intensification progressive autour des bonnes solutions
                self.tau_max = 1.0 / (self.rho * best_ms)
                self.tau_min = self.tau_max / (2 * s.n_ops)
                no_improve = 0
            else:
                no_improve += 1

            # --- Phase 4 : Mise à jour globale de la phéromone ---
            self._global_update(best_order, best_ms)
            # Enregistrer le meilleur makespan pour la courbe de convergence
            convergence.append(best_ms)

            # --- Phase 5 : Mécanisme de redémarrage ---
            # Si aucune amélioration depuis 50 itérations, l'algorithme stagne.
            # On réinitialise toute la phéromone à τ₀ pour relancer l'exploration
            # depuis un état neutre, tout en conservant la meilleure solution en mémoire.
            if no_improve >= 50:
                self.pheromone[:] = self.tau0
                no_improve = 0

            # Affichage de la progression (optionnel)
            if verbose and (it + 1) % 50 == 0:
                print(f"      iter {it+1:4d}/{self.n_iters}  best = {best_ms}")

        return best_ms, best_sched, convergence
