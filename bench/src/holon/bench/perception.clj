(ns holon.bench.perception
  "Perception-only hierarchical active-inference benchmark over synthetic
  multi-room, aliased-room, sensory-dropout and drift graphs. Compares exact
  tree-BP inference with sparse emissions, transition priors and top-down
  couplings against grounding nearest-state and scope-soft centroid baselines,
  plus broken/shuffled top-down coupling ablations. Deterministic, zero-RNG.
  Runner: jolt -A:bench -m holon.bench.perception [out-dir]."
  (:require [clojure.java.io :as io]
            [holon.agent.emission :as em]
            [holon.agent.grounding :as grounding]
            [holon.agent.inference :as inf]
            [holon.agent.inference-perception :as ip]
            [holon.canonical :as canon]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(def states [0 1 2 3])
(def basins [0 1])
(def width 36)
(def train-steps 80)
(def eval-steps 60)
(def novel-bits [33 34 35])
(def novel-every 12)
(def novel-offset 5)
(def drift-eval-offset 20)
(def default-out-dir "bench/results/perception")
(def arms
  [:inference
   :inference-broken-coupling
   :inference-shuffled-coupling
   :grounding
   :scope-soft])

(defn- avg [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- cycle-transitions []
  {0 {1 20.0} 1 {2 20.0} 2 {3 20.0} 3 {0 20.0}})

(defn- base-config [kind signatures macro]
  {:kind kind :signatures signatures :macro macro
   :transitions (cycle-transitions) :forget 0.98})

(defn- multi-room-config []
  (base-config :multi-room
               {0 [0 1 2] 1 [4 5 6] 2 [8 9 10] 3 [12 13 14]}
               {0 0 1 0 2 1 3 1}))

(defn- aliased-room-config []
  {:kind :aliased-room
   :signatures {0 [0 1 2 3] 1 [4 5 6 7] 2 [0 1 2 3] 3 [8 9 10 11]}
   :macro {0 0 1 0 2 1 3 1}
   :transitions {0 {1 20.0} 1 {0 5.0 2 5.0}
                 2 {3 20.0} 3 {0 5.0 2 5.0}}
   :ambiguous #{0 2}
   :forget 0.98})

(defn- dropout-config []
  (assoc (base-config :sensory-dropout
                      {0 [0 1 2 3] 1 [0 1 4 5] 2 [2 3 4 5] 3 [6 7 8 9]}
                      {0 0 1 1 2 0 3 1})
         :dropout? true))

(defn- drift-config []
  (assoc (base-config :drift
                      {0 [0 1 2] 1 [4 5 6] 2 [8 9 10] 3 [12 13 14]}
                      {0 0 1 0 2 1 3 1})
         :drift-signatures {0 [16 17 18] 1 [20 21 22]
                            2 [24 25 26] 3 [28 29 30]}
         :forget 0.85))

(defn- scenario-config [kind]
  (case kind
    :multi-room (multi-room-config)
    :aliased-room (aliased-room-config)
    :sensory-dropout (dropout-config)
    :drift (drift-config)))

(defn- full-coupling [macro-map]
  (vec (for [p basins]
         (let [ws (vec (for [c states]
                         (if (= p (get macro-map c)) 0.4 0.1)))
               total (reduce + 0.0 ws)]
           (mapv #(/ (double %) total) ws)))))

(defn- coupling-matrix [cfg arm]
  (case arm
    :inference-broken-coupling
    (vec (repeat (count basins) (vec (repeat (count states)
                                             (/ 1.0 (double (count states)))))))
    :inference-shuffled-coupling
    (let [g (full-coupling (:macro cfg))]
      (vec (concat (rest g) [(first g)])))
    (full-coupling (:macro cfg))))

(defn- state-transition-counts [cfg]
  (into {}
        (for [from states
              [to c] (get (:transitions cfg) from {})]
          [[from to] (double c)])))

(defn- partition-for [cfg]
  {:micro->basin (into {} (for [s states] [s (get (:macro cfg) s)]))})

(defn- hierarchy-model [cfg arm]
  (let [macro-map (:macro cfg)
        g (coupling-matrix cfg arm)
        seeded (ip/seed-coupling-counts
                (partition-for cfg) states basins
                (state-transition-counts cfg))]
    (inf/make-model {:sizes [(count states) (count basins)]
                     :G [g] :precisions [1.0]
                     :coupling-counts [seeded]})))

(defn- transition-model [cfg]
  (let [m0 (belief/make-action-model
            {:actions 1 :states (count states) :outcomes 1
             :prior 0.1 :forget 1.0})
        trans (:transitions cfg)]
    (assoc m0 :transition-counts
           (vec (for [from states to states]
                  (double (get-in trans [from to] 0.0)))))))

(defn- initial-emission [cfg]
  (em/make-model {:width width :alpha0 1.0 :beta0 9.0
                  :forget (:forget cfg 0.98) :pi-emit 1.2
                  :kbar (count states) :support-threshold 1.0e-9}))

(declare train-centroids)

(defn- inference-arm? [arm]
  (contains? #{:inference :inference-broken-coupling
               :inference-shuffled-coupling} arm))

(defn- init-arm [cfg arm]
  (if (inference-arm? arm)
    {:kind arm
     :emission (initial-emission cfg)
     :action-model (transition-model cfg)
     :hierarchy (hierarchy-model cfg arm)
     :prev-q (vec (repeat (count states) (/ 1.0 (double (count states)))))}
    {:kind arm :centroids (train-centroids cfg)}))

;; --- observations ----------------------------------------------------------

(defn- signature-bits [cfg state eval-index drift?]
  (if (and drift? (= :drift (:kind cfg)))
    (get (:drift-signatures cfg) state)
    (get (:signatures cfg) state)))

(defn- drop-bits [bits]
  (let [n (count bits)]
    (vec (take (max 1 (quot n 2)) bits))))

(defn- observation-for
  [cfg t eval-index]
  (let [s (mod t (count states))
        novel? (and eval-index (= novel-offset (mod eval-index novel-every)))
        drift? (and eval-index (= :drift (:kind cfg))
                    (>= eval-index drift-eval-offset))
        base (signature-bits cfg s eval-index drift?)
        bits (cond
               novel? novel-bits
               (and eval-index (:dropout? cfg)) (drop-bits base)
               :else base)]
    {:state s :mac (get (:macro cfg) s) :bits (vec bits)
     :novel? (boolean novel?)
     :ambiguous? (and eval-index (not novel?)
                      (contains? (:ambiguous cfg) s))
     :drift? (boolean (and drift? (not novel?)))}))

(defn- observations [cfg n base-t eval?]
  (vec (for [i (range n)]
         (observation-for cfg (+ base-t i) (when eval? i)))))

;; --- inference arm ---------------------------------------------------------

(defn- macro-evidence [mac]
  (vec (for [b basins] (if (= b (long mac)) 0.0 -4.0))))

(defn- logsumexp [xs]
  (let [m (reduce max xs)]
    (+ (double m)
       (Math/log (reduce + 0.0 (map #(Math/exp (- (double %) (double m))) xs))))))

(defn- novelty-posterior [emission bits]
  (let [pi (em/sdr-precision emission bits)
        known (mapv #(* pi (em/log-likelihood emission % bits)) states)
        nov (* pi (em/novelty-log-likelihood emission bits))
        lz (logsumexp (conj known nov))]
    (Math/exp (- nov lz))))

(defn- inference-step [arm obs]
  (let [emission (:emission arm)
        psi0 (ip/level0-log-psi
              {:emission emission :states states :bits (:bits obs)
               :action-model (:action-model arm) :action 0
               :prev-q (:prev-q arm) :floor 1.0e-12})
        psi1 (macro-evidence (:mac obs))
        res (inf/tree-bp (:hierarchy arm) [psi0 psi1])
        q0 (first (:marginals res))
        nov (novelty-posterior emission (:bits obs))
        emission' (if (:novel? obs)
                    emission
                    (em/update emission (:bits obs)
                               (zipmap states q0)))]
    {:arm (assoc arm :emission emission' :prev-q q0)
     :posterior q0 :novel-score nov}))

(defn- train-emission [em cfg]
  (reduce (fn [e obs]
            (em/update e (:bits obs) {(:state obs) 1.0}))
          em (observations cfg train-steps 0 false)))

(defn- run-inference [arm cfg]
  (let [trained (assoc arm :emission
                       (train-emission (:emission arm) cfg))
        run (reduce (fn [{:keys [arm records]} obs]
                      (let [{:keys [arm posterior novel-score]}
                            (inference-step arm obs)]
                        {:arm arm
                         :records (conj records
                                        {:truth (:state obs) :posterior posterior
                                         :novel-score novel-score
                                         :novel? (:novel? obs)
                                         :ambiguous? (:ambiguous? obs)
                                         :drift? (:drift? obs)})}))
                    {:arm trained :records []}
                    (observations cfg eval-steps train-steps true))]
    (:records run)))

;; --- grounding / scope-soft baselines -------------------------------------

(defn- train-centroids [cfg]
  (let [counts (into {} (for [s states] [s (vec (repeat width 0.0))]))
        visits (into {} (for [s states] [s 0]))
        train (observations cfg train-steps 0 false)
        counted (reduce (fn [[cs vs] {:keys [state bits]}]
                          [(assoc cs state
                                  (reduce (fn [row b]
                                            (assoc row b (inc (double (get row b)))))
                                          (get cs state) bits))
                           (update vs state inc)])
                        [counts visits] train)]
    (into {}
          (for [s states
                :let [row (get-in counted [0 s])
                      n (double (get-in counted [1 s]))]]
            [s (vec (for [b (range width)]
                      (/ (+ 1.0 (double (get row b 0.0)))
                         (+ 10.0 n))))]))))

(defn- centroid-sim [centroid bits]
  (if (empty? bits)
    0.0
    (double (avg (for [b bits] (get centroid (long b) 0.0))))))

(defn- centroid-sims [centroids bits]
  (mapv #(centroid-sim (get centroids %) bits) states))

(defn- grounding-registry [centroids]
  (assoc (grounding/make-state-registry {:max-active 8})
         :embeddings centroids))

(defn- grounding-posterior [registry bits]
  (let [emb (vec (for [b (range width)] (if (some #{b} bits) 1.0 0.0)))
        nearest (grounding/nearest-state registry emb)
        idx (long (or (some #(when (= % nearest) %) states) 0))]
    (vec (for [s states] (if (= s idx) 1.0 0.0)))))

(defn- scope-soft-posterior [centroids bits]
  (let [sims (mapv #(max 0.0 (double %)) (centroid-sims centroids bits))
        total (reduce + 0.0 sims)]
    (if (pos? total)
      (mapv #(/ (double %) total) sims)
      (vec (repeat (count states) (/ 1.0 (double (count states))))))))

(defn- baseline-step [arm obs]
  (let [centroids (:centroids arm)
        bits (:bits obs)
        registry (grounding-registry centroids)
        posterior (if (= :grounding (:kind arm))
                    (grounding-posterior registry bits)
                    (scope-soft-posterior centroids bits))
        max-sim (reduce max 0.0 (centroid-sims centroids bits))]
    {:posterior posterior
     :novel-score (max 0.0 (- 1.0 (double max-sim)))}))

(defn- run-baseline [arm cfg]
  (vec (for [obs (observations cfg eval-steps train-steps true)
             :let [res (baseline-step arm obs)]]
         {:truth (:state obs) :posterior (:posterior res)
          :novel-score (:novel-score res)
          :novel? (:novel? obs)
          :ambiguous? (:ambiguous? obs)
          :drift? (:drift? obs)})))

;; --- metrics ---------------------------------------------------------------

(defn- argmax-index [v]
  (first (sort-by (fn [i] [(- (double (nth v i))) (long i)])
                  (range (count v)))))

(defn- accuracy-of [records]
  (avg (for [r records]
         (if (= (long (argmax-index (:posterior r))) (long (:truth r)))
           1.0 0.0))))

(defn- brier-of [q truth]
  (reduce + 0.0
          (for [i (range (count q))
                :let [y (if (= i (long truth)) 1.0 0.0)
                      d (- (double (nth q i)) y)]]
            (* d d))))

(defn- logloss-of [q truth]
  (- (Math/log (max 1.0e-12 (double (nth q (long truth)))))))

(defn- confidence [q] (reduce max 0.0 q))

(defn- ece [records]
  (if (empty? records)
    0.0
    (let [rows (map (fn [r]
                      (let [q (:posterior r)]
                        {:bin (min 9 (long (Math/floor (* 10.0 (confidence q)))))
                         :conf (confidence q)
                         :correct (if (= (long (argmax-index q))
                                         (long (:truth r)))
                                    1.0 0.0)}))
                    records)
          bins (group-by :bin rows)
          err (reduce + 0.0
                      (for [[_ rows-b] bins
                            :let [n (count rows-b)
                                  conf (avg (map :conf rows-b))
                                  acc (avg (map :correct rows-b))]]
                        (* (double n) (Math/abs (- conf acc)))))]
      (/ err (double (count rows))))))

(defn- arm-metrics [records cfg]
  (let [known (filterv #(not (:novel? %)) records)
        novel (filterv :novel? records)
        amb (filterv :ambiguous? known)
        drift (filterv :drift? known)
        base {:accuracy (accuracy-of known)
              :brier (avg (map #(brier-of (:posterior %) (:truth %)) known))
              :log-loss (avg (map #(logloss-of (:posterior %) (:truth %)) known))
              :ece (ece known)
              :novelty-known (avg (map :novel-score known))
              :novelty-novel (avg (map :novel-score novel))
              :novelty-separation (- (avg (map :novel-score novel))
                                     (avg (map :novel-score known)))}]
    (cond-> base
      (seq amb) (assoc :ambiguous-accuracy (accuracy-of amb))
      (seq drift) (assoc :post-drift-accuracy (accuracy-of drift)))))

(defn- run-arm [arm cfg]
  (let [model (init-arm cfg arm)
        records (if (inference-arm? arm)
                  (run-inference model cfg)
                  (run-baseline model cfg))]
    (arm-metrics records cfg)))

(defn- run-scenario [kind]
  (let [cfg (scenario-config kind)]
    {:config {:width width :train-steps train-steps :eval-steps eval-steps
              :forget (:forget cfg) :mode (:kind cfg)}
     :arms (into {} (for [arm arms]
                      [arm (run-arm arm cfg)]))}))

(defn run-all
  "Run every synthetic perception scenario and arm; returns summary EDN map."
  []
  {:schema-version 1
   :benchmark :perception
   :no-rng true
   :scenarios
   (into {} (for [kind [:multi-room :aliased-room
                        :sensory-dropout :drift]]
              [kind (run-scenario kind)]))})

(defn run-and-write!
  "Run all scenarios and write canonical summary.edn under out-dir."
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (io/make-parents (str out-dir "/summary.edn"))
   (spit (str out-dir "/summary.edn")
         (str (canon/canonical-edn summary) "\n"))
   summary))

(defn -main [& args]
  (let [out-dir (or (first args) default-out-dir)
        summary (run-and-write! out-dir)]
    (println "Perception benchmark written" (str out-dir "/summary.edn"))
    (doseq [kind [:multi-room :aliased-room :sensory-dropout :drift]
            [arm m] (get-in summary [:scenarios kind :arms])]
      (println (str kind) (str arm)
               (format "acc=%.3f brier=%.3f ece=%.3f nov=%.3f%s"
                       (double (:accuracy m))
                       (double (:brier m))
                       (double (:ece m))
                       (double (:novelty-separation m))
                       (if-let [a (:ambiguous-accuracy m)]
                         (format " amb=%.3f" (double a)) ""))))
    (flush)))
