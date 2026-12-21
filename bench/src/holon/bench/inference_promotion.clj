(ns holon.bench.inference-promotion
  "Stage 5a pre-registered ablation matrix and promotion gate for the unified
  hierarchical active-inference engine. Runs the opt-in hierarchical
  inference-mode runtime against legacy hierarchy/noskill/scope-soft,
  frozen/random controls, the learned/fixed G_l, learned/fixed Pi_l, exact
  tree-BP/top-down-only, Bernoulli emission/scope-soft, with/without habit
  prior, F-driven growth on/off and shuffled-coupling/zero-Pi/no-coupling
  ablations on held-out seeds. Computes paired-seed bootstrap contrasts and
  the documented promotion gate decision without changing defaults.

  Offline deterministic pure-Jolt Doom-shaped and multi-room scenarios are
  used (the external ViZDoom sidecar is not invoked or claimed).

  Runner: jolt -A:bench -m holon.bench.inference-promotion [out-dir]."
  (:require [holon.bench.hierarchical-inference :as hi]
            [holon.bench.hierarchical-inference-engine :as engine]))

(set! *unchecked-math* true)

(def held-out-seeds [21 22 23 24 25 26 27 28])
(def episodes 2)
(def scenarios [:basic :health_gathering :defend_the_center
                :wide_multiroom :multi_room_sparse])
(def default-out-dir "bench/results/inference-promotion")

(def matrix-arms
  [{:arm :hierarchical :inference-mode :hierarchical}
   {:arm :legacy-hierarchy :inference-mode :legacy}
   {:arm :legacy-noskill :inference-mode :legacy :noskill? true}
   {:arm :legacy-scope-soft :inference-mode :legacy :scope-soft? true}
   {:arm :frozen-hierarchical :inference-mode :hierarchical :freeze? true}
   {:arm :random-exploration :random? true}
   {:arm :fixed-G :inference-mode :hierarchical
    :ablate {:learn-coupling? false}}
   {:arm :fixed-Pi :inference-mode :hierarchical
    :ablate {:precision? false}}
   {:arm :top-down-only :inference-mode :hierarchical
    :ablate {:tree-bp? false}}
   {:arm :no-emission :inference-mode :hierarchical
    :ablate {:emission? false}}
   {:arm :no-habit-prior :inference-mode :hierarchical
    :hinf {:combine {:log-habitual-weight 0.0 :log-habitual-warmup 0.0}}}
   {:arm :no-F-growth :inference-mode :hierarchical
    :ablate {:free-energy-growth? false}}
   {:arm :shuffled-coupling :inference-mode :hierarchical
    :ablate {:shuffle-coupling? true}}
   {:arm :zero-Pi :inference-mode :hierarchical
    :ablate {:control? false}}
   {:arm :no-coupling :inference-mode :hierarchical
    :ablate {:coupling? false}}])

(def ablation-arms
  [:fixed-G :fixed-Pi :top-down-only :no-emission :no-habit-prior
   :no-F-growth :shuffled-coupling :zero-Pi :no-coupling])

(def comparators [:legacy-hierarchy :legacy-noskill])

(defn- run-matrix-opts [opts]
  (merge {:seeds held-out-seeds :episodes episodes
          :arms matrix-arms :scenarios scenarios}
         (or opts {})))

(defn- pair-diff [a b seeds]
  (engine/call :paired-ci
                (mapv #(double (get a % 0.0)) seeds)
                (mapv #(double (get b % 0.0)) seeds)))

(defn- scenario-seed-mean [scens kinds label seed]
  (let [vs (for [kind kinds]
             (let [v (get-in scens [kind :arms label :per-seed seed])]
               (if (number? v) (double v) 0.0)))]
    (/ (reduce + 0.0 vs) (double (max 1 (count kinds))))))

(defn- per-seed-series [scens kinds label seeds]
  (into {}
        (for [seed seeds]
          [seed (scenario-seed-mean scens kinds label seed)])))

(defn- aggregate-contrast [scens arm seeds]
  (let [kinds (vec (keys scens))
        a (per-seed-series scens kinds :hierarchical seeds)
        b (per-seed-series scens kinds arm seeds)]
    (assoc (pair-diff a b seeds) :arm-a :hierarchical :arm-b arm)))

(defn- arm-metric [sc arm path]
  (double (get-in sc (concat [:arms arm :latency] path) 0.0)))

(defn- pressure-ok? [sc]
  (every? #(<= (long (arm-metric sc :hierarchical %)) 0)
          [[:spatial-pressure] [:temporal-pressure] [:saturated]]))

(defn- scenario-flags [sc c]
  (let [h (get-in sc [:arms :hierarchical])
        l (get-in sc [:arms :legacy-hierarchy])
        h-step (arm-metric sc :hierarchical [:step-ms :mean])
        l-step (arm-metric sc :legacy-hierarchy [:step-ms :mean])]
    {:h h :l l :h-step h-step :l-step l-step
     :non-inferior? (every? #(>= (double (get-in c [% :lo] -1.0)) -0.05)
                            comparators)
     :gain? (boolean (some #(pos? (double (get-in c [% :lo] 0.0)))
                           comparators))
     :latency-ok? (and (<= h-step 25.0)
                       (<= h-step (+ 1.0 (* 1.5 l-step))))
     :timeout-ok? (and (>= (double (:success-rate h))
                           (double (:success-rate l)))
                       (<= (double (:mean-steps h))
                           (+ 2.0 (double (:mean-steps l)))))
     :capacity-ok? (and (boolean (every? true? (vals (:checks sc))))
                        (pressure-ok? sc))}))

(defn- scenario-gate [kind sc]
  (let [c (:contrasts sc)
        f (scenario-flags sc c)]
    {:scenario kind
     :non-inferior? (boolean (:non-inferior? f))
     :credible-gain? (:gain? f)
     :latency-ok? (boolean (:latency-ok? f))
     :timeout-ok? (boolean (:timeout-ok? f))
     :capacity-ok? (boolean (:capacity-ok? f))
     :legacy-contrast (get c :legacy-hierarchy)
     :noskill-contrast (get c :legacy-noskill)
     :hierarchical-step-ms (:h-step f)
     :legacy-step-ms (:l-step f)}))

(defn- aggregate-checks [scenario-checks agg-contrasts]
  (let [all-non-inferior? (every? :non-inferior? (vals scenario-checks))
        any-gain? (boolean (or (some :credible-gain? (vals scenario-checks))
                               (pos? (double (:lo (get agg-contrasts
                                                       :legacy-hierarchy) 0.0)))
                               (pos? (double (:lo (get agg-contrasts
                                                       :legacy-noskill) 0.0)))))
        latency-ok? (every? :latency-ok? (vals scenario-checks))
        timeout-ok? (every? :timeout-ok? (vals scenario-checks))
        capacity-ok? (every? :capacity-ok? (vals scenario-checks))]
    {:all-non-inferior? (boolean all-non-inferior?)
     :credible-gain? any-gain?
     :latency-ok? (boolean latency-ok?)
     :timeout-ok? (boolean timeout-ok?)
     :capacity-ok? (boolean capacity-ok?)}))

(defn- gate-decision [checks]
  (if (every? true? (vals checks)) :promote :do-not-promote))

(defn- ablation-contrasts [scens _seeds]
  (let [kinds (vec (keys scens))]
    (into {}
          (for [arm ablation-arms]
            [arm (into {}
                       (for [kind kinds]
                         [kind (get-in scens [kind :contrasts arm])]))]))))

(defn- aggregate-ablation-contrasts [scenarios seeds]
  (into {}
        (for [arm ablation-arms]
          [arm (aggregate-contrast scenarios arm seeds)])))

(def ^:private gate-criteria
  {:non-inferiority-reward-margin -0.05
   :credible-gain-reward-ci-lower-positive true
   :latency-budget-ms 25.0
   :latency-max-ratio 1.5
   :timeout-success-margin 0.0
   :timeout-max-extra-steps 2.0
   :capacity-caps-respected true})

(defn- gate-body
  [{:keys [scens seeds scenario-checks agg checks]}]
  {:pre-registered true
   :criteria gate-criteria
   :scenario-checks scenario-checks
   :aggregate-contrasts agg
   :checks checks
   :ablation-contrasts (ablation-contrasts scens seeds)
   :aggregate-ablation-contrasts (aggregate-ablation-contrasts scens seeds)
   :decision (gate-decision checks)
   :decision-note
   "Promote to Stage 5b single-path cutover only; no default changes here."
   :defaults-changed? false})

(defn compute-gate
  "Compute the pre-registered promotion gate decision from a sweep matrix."
  [matrix]
  (let [scens (:scenarios matrix)
        seeds (:seeds matrix)
        scenario-checks (into {}
                              (for [kind (vec (keys scens))]
                                [kind (scenario-gate kind
                                                     (get scens kind))]))
        agg (into {}
                  (for [arm comparators]
                    [arm (aggregate-contrast scens arm seeds)]))
        checks (aggregate-checks scenario-checks agg)]
    (gate-body {:scens scens :seeds seeds :scenario-checks scenario-checks
                :agg agg :checks checks})))

(defn run-all
  "Run the Stage 5a ablation matrix and promotion gate. Optional opts may
  override :seeds/:episodes/:arms/:scenarios for bounded tests."
  ([] (run-all {}))
  ([opts]
   (let [matrix (hi/run-matrix (run-matrix-opts opts))
         gate (compute-gate matrix)]
     (assoc matrix
            :benchmark :inference-promotion
            :stage :5a
            :gate gate
            :arms (mapv :arm (or (:arms opts) matrix-arms))))))

(defn run-and-write!
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (engine/write-canonical! (str out-dir "/summary.edn") summary)
   summary))

(defn -main [& args]
  (let [dir (or (first args) default-out-dir)
        summary (run-and-write! dir)
        gate (:gate summary)]
    (println "inference-promotion summary:" dir)
    (println "gate decision:" (:decision gate) (:checks gate))
    (doseq [[kind sc] (:scenario-checks gate)]
      (println (name kind)
               (select-keys sc [:non-inferior? :credible-gain? :latency-ok?
                                :timeout-ok? :capacity-ok?
                                :hierarchical-step-ms :legacy-step-ms])))
    (flush)))
